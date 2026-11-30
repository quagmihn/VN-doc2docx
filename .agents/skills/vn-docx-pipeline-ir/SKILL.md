---
name: vn-docx-pipeline-ir
description: Use when changing VN-Doc2Docx stage contracts or debugging coordinates, layout, region OCR, tables, Vietnamese text or multipage ordering in its intermediate representation.
---

# Pipeline và hợp đồng IR

Mục tiêu là truy vết được thay đổi qua IR và giữ nội dung tài liệu tiếng Việt giữa các stage.

## Cách dùng

Gọi `$vn-docx-pipeline-ir` cùng lỗi hoặc thay đổi cần kiểm tra, chẳng hạn bbox của ô gộp sai sau deskew. Dùng skill đánh giá khi câu hỏi chính là chất lượng mô hình trên một tập dữ liệu.

1. Đọc quy tắc Graphify trong `AGENTS.md` và biên dự kiến trong `ARCHITECTURE.md`. Đối chiếu schema, caller và test thực tế. Nếu biên đang được thiết kế, ghi rõ hợp đồng đề xuất.
2. Xác định stage đầu tiên tạo giá trị sai. Với lỗi hình học, ghi hệ tọa độ và đơn vị ở từng biên, kích thước ảnh, phép đổi tọa độ, hướng ánh xạ và quy ước biên ảnh. Giữ danh tính trang nguồn và quan hệ block–cell khi đổi tọa độ hoặc thứ tự.
3. Chạy một fixture nhỏ qua entry point bình thường với stub cho model nặng. Kiểm tra layout trước khi gọi OCR theo vùng. Khi sửa lỗi, tái hiện trước khi chỉnh hợp đồng hoặc logic.
4. Kiểm tra round-trip JSON của `PageIR` và `DocumentIR` tại các biên bị ảnh hưởng. Bao phủ bbox hợp lệ và bất hợp lệ, quan hệ row/column span, thứ tự đọc và tiếng Việt nguyên dấu khi các trường này bị tác động. Theo quy ước Unicode của dự án, kiểm tra cả văn bản nguồn và kết quả hiệu chỉnh. Gắn dấu hiệu thiếu hoặc bất định tại nơi schema hỗ trợ.

## Xác minh

Với lỗi deskew và ô gộp, chọn một góc đã biết. Đối chiếu các góc đã biến đổi và bbox trục song song bao quanh chúng trong sai số đã định. Nếu hợp đồng yêu cầu kiểm tra ánh xạ ngược, thực hiện trên điểm hoặc góc gốc. Bbox bao của vùng xoay có thể mất thông tin về hình gốc. Xác thực ID ô/trang, span, chuỗi nguyên dấu và thứ tự sau round-trip. Lưu lệnh chạy, kết quả regression và stage đầu tiên sai vào báo cáo. Chỉ ghi nhận tích hợp khi fixture đi qua các biên liên quan.
