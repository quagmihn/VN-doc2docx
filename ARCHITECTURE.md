# Kiến trúc VN-Doc2Docx

## Luồng thực thi

```mermaid
flowchart LR
    S["Ảnh nguồn"] --> P["Chuẩn hóa EXIF / warp tùy chọn"]
    P --> L["Model 2 · vùng và dòng"]
    L --> O["Model 1 · OCR theo vùng"]
    L --> M["Model 3 · thứ tự trang"]
    O --> M
    M --> C["Fusion và DocumentIR"]
    C --> D["DOCX / PDF / JSON"]
```

| Thành phần | Trách nhiệm |
|---|---|
| `data/` | Import manifest, kiểm tra ID nguồn và trùng ảnh qua split, synthesize, tiền xử lý ảnh và biến đổi bbox. |
| `models/model1_ocr.py` | CRNN CTC và CNN–Transformer kèm loss chữ gốc, dấu cấu tạo, dấu thanh. |
| `models/model2_layout.py` | Detector CNN và FPN–attention. Ghép query–ground truth, cấu trúc cha/con, style và thứ tự đọc. |
| `models/model3_order.py` | CNN và text pairwise. Bản cải tiến thêm layout, set attention, adjacency/endpoint và loss chu trình. |
| `training/`, `evaluation/` | Train/eval độc lập, checkpoint, số liệu model/system, ablation. |
| `fusion/`, `pipeline.py` | Kiểm tra checkpoint, chạy stage theo thứ tự và nạp tuần tự, hiệu chuẩn, gộp cấu trúc. |
| `schemas.py` | `DocumentIR`, `PageIR`, `LayoutBlock`, `Box`, `TableCell`, style và text hypotheses. |
| `exporters/`, `main.py`, `app.py` | Kết xuất đối tượng Word/PDF, CLI và review Streamlit. |

## Hợp đồng dữ liệu

Ảnh đi qua layout trước khi tạo crop OCR. Tọa độ của model layout là xyxy chuẩn hóa. IR dùng xyxy pixel của ảnh sau tiền xử lý, kèm ma trận từ ảnh đã chuẩn hóa EXIF. `source_id` giữ danh tính ảnh đầu vào. `position` là thứ tự xuất và phải liên tục. Quan hệ cha hợp lệ, ô gộp không chồng lấp và mọi hoán vị ứng viên chứa từng trang thật đúng một lần. Style lưu phân loại observed/estimated.

Checkpoint của mỗi mô hình chứa task, biến thể, cấu hình, optimizer, scheduler, epoch và metric. Pipeline yêu cầu đủ ba checkpoint đúng loại. Kết quả fixture và kết quả checkpoint tổng hợp có chế độ provenance riêng. Dữ liệu lưu ở ảnh cục bộ, JSONL, JSON IR và checkpoint. Ứng dụng không cần cơ sở dữ liệu.

## Môi trường đã kiểm tra

Arch Linux, Python 3.12.14 trong `.venv`, PyTorch 2.8.0 CUDA 12.6 và RTX 3050 Laptop 6 GiB, driver 620.73.04. CPU, CUDA và profile lite đã qua smoke. OCR improved có thể bật recompute bằng `model.gradient_checkpointing` khi huấn luyện. Các profile nằm ở `configs/profiles.yaml`. [Kết quả](TEST_REPORT.md)

## Phạm vi nghiên cứu

Xem [RESEARCH.md](RESEARCH.md) cho loss, tham chiếu và tiêu chí đo. Kế hoạch adapter ONNX nhẹ trước đây vẫn là phương án triển khai sau benchmark. Các giới hạn thực tế về dữ liệu, độ lớn của trang, bảng, font, chữ viết tay và khuôn hành chính được theo dõi ở [KNOWN_ISSUES.md](KNOWN_ISSUES.md).
