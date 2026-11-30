# Kế hoạch triển khai

[Tiến độ](PROGRESS.md) ghi trạng thái bàn giao. Tài liệu này giữ phạm vi, các bước và tiêu chí nghiệm thu của từng mốc.

## Thiết lập môi trường Codex

**Kết quả** — Hoàn tất các bước thiết lập và kiểm tra trong [TEST_REPORT.md](TEST_REPORT.md).

**Mục tiêu** — Một phiên Codex mới có thể tìm thấy quy tắc dự án, skill phù hợp, tài liệu và bằng chứng kiểm tra trong workspace.

**Phạm vi** — Cấu hình và tài liệu cục bộ của VN-Doc2Docx. Giữ đặc tả hiện có, hook, tài liệu gốc và graph cũ. Phần triển khai ứng dụng thuộc mốc sau.

- [x] Kiểm kê thư mục, Git, runtime và plugin/skill. Đối chiếu graph cũ với tệp trong workspace.
- [x] Cập nhật hướng dẫn agent và bộ tài liệu. Lưu khác biệt giữa đặc tả pipeline nhẹ và đặc tả nghiên cứu trong [DECISIONS.md](DECISIONS.md).
- [x] Tạo skill cho IR/pipeline, đánh giá mô hình và xuất tài liệu. Xác minh frontmatter, discovery và tình huống mẫu.
- [x] Tạo graph local từ nội dung dự án. Kiểm tra truy vấn, nguồn của node, cạnh và bộ lọc.
- [x] Kiểm tra từ tiến trình CLI mới, review cấu hình, rồi ghi lệnh và kết quả thực tế trong [TEST_REPORT.md](TEST_REPORT.md).

## Mốc trước đó — Hợp đồng IR của MVP

1. D-004 chốt kiến trúc PyTorch. Python 3.12 và CUDA/CPU đã được kiểm tra.
2. Xác định biên tọa độ, định danh trang, thứ tự và quy ước ô gộp trong `schemas.py`.
3. Thêm regression test round-trip tiếng Việt, bbox bất hợp lệ, ô gộp và hoán vị nhiều trang.
4. Cài dependency đã pin và chạy hai luồng fixture/checkpoint. Lưu bằng chứng ngay trong `TEST_REPORT.md`.

**Nghiệm thu** — Test chạy lặp lại trên CPU, JSON round-trip giữ dữ liệu tiếng Việt và cấu trúc bảng, lỗi hợp đồng có thông báo truy vết được. Kết quả chạy thử tổng hợp được ghi rõ trong báo cáo.

## Triển khai bản nghiên cứu PyTorch

- [x] Khóa dependency Python 3.12 trong môi trường riêng. Đo CUDA bằng tensor thật nếu wheel và driver tương thích.
- [x] Ba mô hình độc lập với hợp đồng tensor chung, regression test, loss có gradient và hai biến thể mô hình.
- [x] Dữ liệu chuẩn hóa, chia theo nguồn, fixture tổng hợp và runner train/eval chung. Kiểm tra bằng sáu lần train nhỏ và load checkpoint.
- [x] IR có cấu trúc, fusion hiệu chuẩn và pipeline với chế độ demo tường minh. Kiểm chứng DOCX có bảng chỉnh sửa được và PDF trích xuất được tiếng Việt.
- [x] UI cục bộ, tài liệu sử dụng/nghiên cứu và kết quả thực tế. Benchmark dữ liệu thật ghi NOT RUN tới khi dữ liệu được chuẩn bị.

Thiết kế ưu tiên mô hình trainable nhẹ và biên adapter. Hợp đồng chung gồm ảnh float NCHW, bbox xyxy chuẩn hóa trong model layout, token UTF-8/NFC, mask boolean và ID trang đầu vào tách khỏi rank. Tập kiểm thử tổng hợp được tạo trong output cục bộ.

## Việc tiếp theo — dữ liệu thật và đối chứng

- [ ] Xin quyền truy cập một tập chữ in, một tập chữ viết tay và tài liệu tiếng Việt nhiều trang. Ghi phiên bản, license và ID nguồn ổn định.
- [ ] Import mẫu nhỏ theo adapter, kiểm tra bbox, chuẩn NFC, trùng ảnh và split theo tài liệu/người viết. Mở rộng parser theo schema đã kiểm tra của từng bản phát hành.
- [ ] Train baseline trên dữ liệu được phép, lưu run cố định. Sau đó ghép oracle/predicted ordering, chuẩn bị tham chiếu fusion và chạy A–E theo cùng phân hoạch.
