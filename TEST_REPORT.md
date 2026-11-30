# Báo cáo kiểm tra

## 2026-11-30 — Môi trường phát triển

**Phạm vi** — Thư mục dự án, runtime đang có và cấu hình Codex/Graphify. Kiểm thử ứng dụng sẽ có sau khi có mã và entry point.

| Kiểm tra | Kết quả |
|---|---|
| `codex --version`, `graphify --version`, `git --version`, `python --version`, `uv --version` | Codex CLI 0.172.0, Graphify 0.9.123, Git 2.56.1, Python 3.14.10 và uv 0.13.10. |
| `codex login status` và `codex doctor --summary --no-color` | CLI thấy đăng nhập ChatGPT. Doctor báo 20 đạt, 1 idle, 2 ghi chú, 0 cảnh báo và 0 lỗi. Kết nối WebSocket thành công. |
| `codex plugin list --json` và `codex exec --ephemeral --json -s read-only` | Superpowers 7.0.1 và Ponytail 5.3.3 đã cài và bật theo CLI. Một phiên mới đọc trực tiếp hai tệp skill trong cache và áp dụng systematic debugging/Ponytail vào lỗi bbox giả lập. |
| App Server `plugin/read` | Ponytail báo đã cài và bật. Catalog remote trả Superpowers 7.0.1 và danh sách skill nhưng cờ cài/bật là false ở request này. `skills/list` không liệt kê Superpowers trong probe này. CLI phiên mới đã đọc và áp dụng skill Superpowers. |
| Codex App Server `skills/list`, `forceReload: true` | Nạp ba skill `vn-docx-*`, UI UX Pro Max, skill-creator và hai bản Graphify giống nhau ở phạm vi repo/user. Không có lỗi nạp. UI UX Pro Max được kiểm tra discovery trong phạm vi thiết lập. Ponytail cũng xuất hiện dưới tên `ponytail:ponytail`. |
| Skill-creator `quick_validate.py` | Ba skill do dự án tạo qua validator. |
| Đánh giá skill bằng tình huống giả lập | Thử trước và sau khi có skill cho lỗi tọa độ bảng OCR, rò rỉ split và xuất tài liệu. Sau forward test, làm rõ cách kiểm phép biến đổi, giao thức metric và cách kiểm chỉnh sửa DOCX. |
| `graphify hook-check` với payload Bash mẫu | Exit 0, không có stdout. Mã lệnh Graphify 0.9.123 xác nhận hook được giữ để tương thích và không tự cập nhật graph. |
| `git check-ignore -v` | Mẫu `.env`, dataset, tài liệu riêng, checkpoint, output, DOCX/PDF, `auth.json` và HTML graph khớp bộ lọc. |
| `graphify update .`, `query`, `section`, `path`, `explain`, `diagnose multigraph` | Graph từ 8 tệp Markdown gốc có 31 node, 45 cạnh và 7 cộng đồng, với 0 token trích xuất LLM. Truy vấn và truy vết đến source đúng. Diagnostic trên graph đã lưu có 0 cạnh thiếu đầu mút, đầu mút treo, tự nối hoặc trùng. |
| Graphify trên corpus thử riêng | 3 nguồn hợp lệ được lập chỉ mục, gồm một hàm Python mẫu. 20 đường dẫn nhạy cảm, dependency hoặc artifacts giả bị loại. Sửa một heading thì incremental update lập chỉ mục heading mới. |
| Phiên CLI mới và resume | Phiên `codex exec` read-only đọc được bàn giao, trả đúng mốc IR, tên skill và lệnh resume. Trong repo tạm, `codex exec resume <session-id>` khôi phục đúng thread và mã fixture. |
| Review độc lập và checksum | Vá phạm vi bỏ lọc `auth.json`, PDF viết hoa và thư mục `input/`, rồi chạy lại corpus thử. Checksum xác nhận hook Codex, prompt gốc và bản graph được lưu riêng giữ nguyên nội dung. |
| `nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader` | GPU được nhận, driver 620.73.04 và VRAM 6144 MiB. |
| `python -m pytest --version` | Exit 1 với `No module named pytest`. Thư mục dự án chưa có test suite. |
| Kiểm tra dependency/runtime ứng dụng | Python hệ thống chưa có Pydantic, OpenCV, ONNX Runtime, python-docx, FastAPI, PyTorch hoặc PyYAML. Không tìm thấy `libreoffice`, `soffice`, `pdftotext` hoặc `docker` trên PATH. |

## Cách chạy lại kiểm tra cục bộ

```bash
git status --short --branch
codex --version
codex plugin list | rg '^(superpowers|ponytail)@'
graphify --version
graphify update .
graphify query "Kiến trúc đích của pipeline" --budget 700
graphify section "Kiến trúc đích của pipeline" --max-chars 550
graphify diagnose multigraph
```

Để xác minh discovery bằng giao thức đúng phiên bản, tạo schema bằng `codex app-server generate-json-schema --out <thư-mục-tạm>`. Gọi `initialize`, gửi thông báo `initialized`, rồi gọi `skills/list` với `cwds` trỏ đến thư mục dự án và `forceReload: true`. Chạy validator của skill-creator bằng Python có PyYAML. Máy này có PyYAML trong môi trường riêng của Graphify.

Phép chạy tổng hợp của pipeline, benchmark, smoke training ứng dụng và khả năng chạy CUDA của framework vẫn chưa được xác minh.

## 2026-11-30 — Bản nghiên cứu PyTorch

- **Môi trường** — Arch Linux, Python 3.12.14 trong `.venv`, PyTorch 2.8.0+cu126, RTX 3050 Laptop với 6144 MiB VRAM, driver 620.73.04. `uv pip check` xác nhận 87 package tương thích. Tensor CUDA backward trả gradient hữu hạn. Compileall Python thành công.
- **Suite** — `.venv/bin/python -m pytest -q` chạy **43 test đạt**, 5 cảnh báo deprecation SWIG của PyMuPDF. Bao phủ NFC/diacritic, forward/loss/gradient, checkpointing, bố cục, biến đổi hình học, mask/rank, chunk dài, import Parquet có ảnh, trùng ảnh xuyên split, IR và hai định dạng xuất.
- **Luồng CPU** — `scripts/smoke.sh outputs/final-cpu` chạy độc lập sáu biến thể với tối đa hai batch train, một epoch, batch size 2 và seed 42. Manifest có sáu nhóm tài liệu tổng hợp, gồm bốn train, một validation và một test. Chạy eval test tối đa hai batch. Artifact ở `outputs/final-cpu/`.

| Model | Biến thể | Train loss | Test loss | Metric test và support |
|---|---|---:|---:|---|
| OCR | Baseline | 36,833879 | 27,388872 | CER 1,000 trên 4 dòng |
| OCR | Improved | 7,495697 | 7,160630 | CER 1,773 trên 4 dòng |
| Layout | Baseline | 7,613422 | 6,918170 | mAP@50 bằng 0 trên 2 trang |
| Layout | Improved | 17,226222 | 16,043036 | mAP@50 bằng 0 trên 2 trang |
| Ordering | Baseline | 0,815954 | 0,825111 | Pairwise accuracy bằng 0 trên 1 tài liệu |
| Ordering | Improved | 1,200649 | 1,193936 | Pairwise accuracy bằng 0 trên 1 tài liệu |

Không dùng các số này để so sánh nghiên cứu. Loss khác hàm giữa các biến thể. CER có thể vượt 1 khi số phép chèn lớn. Các mẫu đều là chữ in tổng hợp.

| Phép chạy bổ sung | Kết quả thực tế |
|---|---|
| `training.train_{ocr,layout,order} --device cuda --profile lite --epochs 1 --steps 1 --variant improved` | Ba lần chạy tổng hợp thành công. Peak allocated MiB lần lượt 221,63 · 24,18 · 19,86. Dữ liệu và artifact ở `outputs/verified-cpu/data/` và `outputs/verified-gpu/`. |
| `training.train_order --resume outputs/final-cpu/order/baseline/latest.pt --epochs 2` | Nạp checkpoint có hash manifest, chạy tiếp tới epoch 2. Review đã tái hiện và chặn resume khi dữ liệu đổi. |
| CLI fixture và CLI checkpoint | Fixture tạo hai trang có văn bản trích xuất được và bảng Word ô gộp. Lần dùng ba checkpoint tạo `model.docx`, `model.pdf` và `model.json`. JSON xác thực hai trang, 12 vùng có bất định và mode `synthetic-checkpoints`. |
| `training.train_fusion` | Tối ưu một nhóm validation mô phỏng với hai ứng viên. Đọc priors và nhiệt độ trong pipeline checkpoint. Kết quả ghi `outputs/checkpoint-reconstruction/fusion.json`. |
| `evaluation.eval_system`, `evaluation.ablation_study` | Đã chạy score fixture đối chiếu, score pipeline checkpoint và ablation A1/D4 tổng hợp. Ma trận tổng hợp ghi 2 SYNTHETIC, 24 NOT RUN. Các metric thô và trạng thái ở `outputs/evaluation-smoke/` và `outputs/final-cpu/system.json`. |
| `evaluation.eval_layout --overlays` | Tạo ảnh overlay ground truth và dự đoán trong `outputs/final-cpu/overlays/`. |
| `data.prepare_datasets pages` | Raster hóa PDF mẫu có hai trang. Đường DOCX nguồn cần LibreOffice nên chưa chạy. |
| Streamlit AppTest và HTTP loopback | Xem trước fixture, thay thứ tự, tạo nút tải PDF. Server trả `ok` tại `127.0.0.1` và được dừng sau phép thử. |
| `evaluation.eval_trocr` | Snapshot TrOCR nhỏ khởi tạo tổng hợp chạy cục bộ, đọc safetensors và processor. 14 ảnh test synthetic qua adapter. Checkpoint TrOCR pretrained thực là NOT RUN. |

Chưa tải hoặc huấn luyện trên dataset thật. Benchmark thực địa, local AI thật, và toàn bộ ablation có đối chứng dữ liệu thật là **NOT RUN**. Xem [KNOWN_ISSUES.md](KNOWN_ISSUES.md) về các giới hạn.

Graphify đã lập chỉ mục cả ba file mô hình và pipeline. Chẩn đoán tìm thấy hai cạnh tự nối khớp với đệ quy trong `evaluation/ablation_study.py::_flatten` và `training/batches.py::to_device`. Không có cạnh thiếu đầu mút, treo, trùng hay gộp mất. Không có nguồn từ venv, dataset, checkpoint hoặc output.

Các thay đổi mã nằm trong `data/`, `models/`, `training/`, `evaluation/`, `fusion/`, `exporters/`, `tests/` và bốn tệp entry point/hợp đồng `app.py`, `main.py`, `pipeline.py`, `schemas.py`. Cấu hình mới gồm `configs/*.yaml`, `.streamlit/config.toml`, `requirements.txt` và `scripts/smoke.sh`. Tài liệu thêm gồm README, RESEARCH, danh mục dataset và ba ghi chú mô hình dưới `docs/`. Các tài liệu bàn giao và graph được cập nhật theo trạng thái đã kiểm tra.
