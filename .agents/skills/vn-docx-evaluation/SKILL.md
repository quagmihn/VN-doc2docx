---
name: vn-docx-evaluation
description: Use when preparing VN-Doc2Docx datasets, designing Vietnamese OCR/layout/page-order experiments, checking model training, or reviewing benchmark results.
---

# Dữ liệu và đánh giá mô hình

Mục tiêu là tái lập phép đo và phát hiện rò rỉ dữ liệu, sai cách tính metric hoặc kết luận vượt mức bằng chứng.

## Cách dùng

Gọi `$vn-docx-evaluation` cùng dataset, cấu hình, checkpoint hoặc bảng kết quả cần kiểm tra, chẳng hạn so sánh CER giữa baseline và phương án cải tiến.

1. Đối chiếu roadmap với parser, dataset adapter và metric thực tế. Ghi nguồn, phiên bản dữ liệu và điều kiện sử dụng. Giữ tài liệu riêng, thông tin định danh và checkpoint ngoài Git, graph và báo cáo chia sẻ.
2. Chia tập theo tài liệu, người viết hoặc nhóm nguồn trước khi crop, tăng cường dữ liệu hoặc xáo trang. Kiểm tra giao giữa tập train, validation và test bằng ID nhóm. Xem lại nguồn augmentation và near-duplicate nếu có dấu hiệu rò rỉ.
3. Ghi revision, lệnh, seed, split/manifest, cấu hình model, checkpoint và môi trường. Dùng cùng split, preprocessing và metric khi so baseline với bản cải tiến. Chỉ dựa vào validation để chọn checkpoint hoặc hiệu chỉnh trọng số fusion.
4. Đo đúng mục tiêu. Với OCR, cố định chuẩn Unicode, khoảng trắng, tokenization WER, cách tổng hợp và xử lý tham chiếu rỗng. Ghi CER/WER trước và sau hiệu chỉnh. Với layout, ghi IoU, lớp và cách tính mAP@50/mAP@50:95. Với ordering, ghi pairwise accuracy, Kendall’s tau, exact sequence match và xử lý trường hợp hoà.
5. Gắn nhãn từng kết quả theo phép chạy CPU với stub, fixture/dữ liệu tổng hợp, smoke training mô hình thật hoặc benchmark dữ liệu thực. Nếu phát hiện giao split, cách ly phép đo cũ, chia lại rồi chạy lại cả baseline và phiên bản so sánh.

## Xác minh

Bằng chứng tối thiểu gồm lệnh đã chạy, số mẫu hoặc nhóm từng split, kết quả kiểm tra giao ID và đầu ra metric thực tế. Với tuyên bố về trainable model, kiểm tra loss hữu hạn, gradient của tham số cần huấn luyện và nhánh cải tiến được sử dụng. Chỉ báo chất lượng trên dữ liệu thực khi phép đo tương ứng đã chạy.
