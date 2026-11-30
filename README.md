# VN-Doc2Docx

VN-Doc2Docx tái dựng ảnh trang tài liệu thành DOCX chỉnh sửa được hoặc PDF có lớp văn bản tiếng Việt. Dự án gồm ba mô hình PyTorch có thể huấn luyện độc lập, một IR Pydantic và giao diện Streamlit cục bộ. Thử nghiệm hiện có dùng dữ liệu tổng hợp. [Kết quả kiểm tra](TEST_REPORT.md) · [Thiết kế nghiên cứu](RESEARCH.md)

## Cài đặt

Dùng Python 3.12, uv và một font TrueType có đầy đủ ký tự tiếng Việt. Trên Arch, có thể dùng Noto Sans có sẵn trong thư mục font của hệ thống. Nếu dùng font khác, đặt `VN_DOCX_FONT` bằng đường dẫn tệp TTF. LibreOffice chỉ cần khi raster hóa DOCX làm dữ liệu. PDF đầu ra dùng ReportLab.

```bash
cd ~/Project/vn-doc2Docx
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu'
uv pip install --python .venv/bin/python -r requirements.txt
uv pip check --python .venv/bin/python
source .venv/bin/activate
```

Với driver tương thích CUDA 12.6, thay URL `/whl/cpu` và phiên bản `+cpu` bằng `/whl/cu126` và `+cu126` khi tạo môi trường. `lite` là profile mặc định dưới 10 GiB VRAM. Dùng `--device cpu` để chạy không cần GPU.

## Chạy bản mẫu

```bash
python -m data.synthetic_generator --out outputs/synthetic
python main.py outputs/synthetic/doc-000/page-{2,1}.png \
  --demo-manifest outputs/synthetic/demo.json \
  --out outputs/demo.docx --json outputs/demo.json
python main.py outputs/synthetic/doc-000/page-{2,1}.png \
  --demo-manifest outputs/synthetic/demo.json --out outputs/demo.pdf
scripts/smoke.sh outputs/smoke-local
```

Demo lấy cấu trúc và văn bản từ nhãn fixture. Script smoke chạy pytest, huấn luyện và đánh giá sáu biến thể trên các split tổng hợp riêng rồi kiểm tra hai lệnh xuất. Dùng một đường dẫn output mới cho mỗi lần chạy.

## Chuẩn bị dữ liệu

[Danh mục dataset](dataset-needed.txt) ghi nguồn phát hành, quyền truy cập và cách chuyển đổi đã xác minh. Dữ liệu thật mặc định ở `Datasets/`. Lệnh download chỉ tải mẫu tệp và revision được chỉ rõ.

```bash
python -m data.prepare_datasets import --source Datasets/my_lines.csv \
  --task ocr --field-map '{"transcript":"text","writer_id":"group_id"}' \
  --out Datasets/prepared/ocr.jsonl
python -m data.prepare_datasets pages Datasets/authorized-document.pdf Datasets/local-pages
```

Manifest OCR gồm `image`, `text`, `group_id`, `split` và cờ `handwritten` tùy chọn. Layout dùng `regions` với `label` và `bbox` dạng xyxy pixel. Ordering dùng `pages` với `image`, `text`, `layout` gồm tám đặc trưng và `rank` chỉ dành cho loss/metric. Loader hỗ trợ JSON, JSONL, CSV, Parquet và import COCO. COCO cần nhóm nguồn đáng tin cậy và ánh xạ lớp tương thích. Kiểm tra giao split theo nhóm và hash ảnh khi nhập.

## Huấn luyện và đánh giá từng mô hình

```bash
python -m training.train_ocr    --config configs/ocr.yaml    --variant baseline
python -m training.train_ocr    --config configs/ocr.yaml    --variant improved
python -m training.train_layout --config configs/layout.yaml --variant improved
python -m training.train_order  --config configs/order.yaml  --variant improved

python -m evaluation.eval_ocr    --checkpoint checkpoints/ocr/improved/best.pt
python -m evaluation.eval_layout --checkpoint checkpoints/layout/improved/best.pt
python -m evaluation.eval_order  --checkpoint checkpoints/order/improved/best.pt
```

Mỗi lệnh dùng đúng một manifest. Resume yêu cầu hash manifest khớp checkpoint. Với layout, `--overlays outputs/overlays` vẽ ground truth màu xanh và vùng dự đoán màu đỏ. Dùng `--manifest` để chỉ định dữ liệu riêng, `--profile` để chọn độ phân giải, `--pretrained` để nạp tensor tương thích và `--resume` với `--epochs` lớn hơn epoch đã lưu. Có thêm `--backbone-only` và `--freeze-backbone`. TensorBoard, CSV, JSON và cả checkpoint best/latest nằm trong thư mục chạy. Đánh giá ordering trên dữ liệu oracle và dự đoán bằng hai manifest cùng split có trường `text` và `layout` tương ứng.

Baseline ngoài tùy chọn là snapshot TrOCR **cục bộ** với processor và `safetensors`. Cài `transformers==4.55.4` trong venv rồi chạy `python -m evaluation.eval_trocr --model-dir weights/trocr --manifest Datasets/prepared/ocr.jsonl`. Đo trên tiếng Việt trước khi dùng làm đối chứng.

## Fusion, pipeline và ứng dụng

```bash
python -m training.train_fusion --validation Datasets/fusion-val.jsonl --out outputs/fusion.json
python main.py inputs/page-2.jpg inputs/page-1.jpg \
  --layout-checkpoint checkpoints/layout/improved/best.pt \
  --ocr-checkpoint checkpoints/ocr/improved/best.pt \
  --order-checkpoint checkpoints/order/improved/best.pt \
  --fusion-weights outputs/fusion.json --out outputs/reconstructed.pdf \
  --json outputs/reconstructed.json
streamlit run app.py
```

Manifest fusion chứa một dòng mỗi tài liệu validation với `group_id`, `split: val`, và `candidates`. Mỗi ứng viên có `confidence` với các khóa `ocr/layout/order`, `quality` chuẩn hóa từ tham chiếu và tùy chọn `stage_quality` để fit nhiệt độ. Pipeline hỗ trợ `fusion.mode` sequential, uniform, fixed và adaptive. `--local-ai` chỉ chấp nhận endpoint HTTP loopback được chọn rõ. Giao diện mặc định bind `127.0.0.1`, tắt telemetry Streamlit và có thể xem/đổi thứ tự trang trước khi lưu.

Chọn đuôi `.docx` hoặc `.pdf`. `--mode editable` ưu tiên cấu trúc logic. `--mode fidelity` giữ thuộc tính ước lượng và asset còn nhận dạng được. Mẫu hành chính là profile trình bày tùy chọn. Nếu áp dụng tiêu chuẩn pháp lý, đối chiếu văn bản hiện hành và tài liệu thực trước khi nghiệm thu. [Nghị định 30/2020/NĐ-CP](https://vanban.chinhphu.vn/default.aspx?docid=199378&pageid=27160)

Pipeline yêu cầu ba checkpoint độc lập và yêu cầu thêm `--allow-synthetic-checkpoints` khi mô hình học từ fixture. Tiền xử lý tùy chọn trong `configs/pipeline.yaml` gồm deskew và `perspective_corners` có bốn điểm TL–TR–BR–BL hoặc null cho từng ảnh. Tệp JSON giữ vùng bất định, hoán vị ứng viên và cơ sở tọa độ.

## Thí nghiệm nghiên cứu

```bash
python -m evaluation.ablation_study --out-dir outputs/ablation
python -m evaluation.ablation_study --plan configs/ablation.local.json --out-dir outputs/ablation-run
python -m evaluation.eval_system --reference Datasets/ref.json --prediction outputs/reconstructed.json \
  --reference-render Datasets/ref.pdf --prediction-render outputs/reconstructed.pdf --out outputs/system.json
```

Tạo kế hoạch cục bộ theo [RESEARCH.md](RESEARCH.md). Kết quả chưa chạy được đánh dấu **NOT RUN**. [Kiến trúc](ARCHITECTURE.md) · [Tiến độ](PROGRESS.md) · [Vấn đề còn mở](KNOWN_ISSUES.md)
