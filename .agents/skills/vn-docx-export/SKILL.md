---
name: vn-docx-export
description: Use when implementing or validating editable DOCX, searchable PDF, Vietnamese rendering, reading order, page breaks, merged tables or administrative styles in VN-Doc2Docx exports.
---

# Xác minh xuất tài liệu

Mục tiêu là kiểm tra khả năng chỉnh sửa, tìm kiếm và độ trung thực của đầu ra từ `DocumentIR`.

## Cách dùng

Gọi `$vn-docx-export` cùng file xuất hoặc thay đổi ở builder, chẳng hạn kiểm tra một bảng ô gộp trong DOCX và phần chữ có dấu trong PDF.

1. Đối chiếu schema, builder và đường gọi xuất file. Chọn fixture nhỏ, có văn bản tiếng Việt nguyên dấu, bảng có ô gộp và nhiều trang nếu thay đổi liên quan đến ngắt trang. Ghi thứ tự và nội dung kỳ vọng trước khi xuất.
2. Xuất bằng entry point bình thường. Mở DOCX bằng parser để kiểm tra đoạn, heading, bảng, span ô, dấu và thứ tự. Khi nghiệm thu khả năng chỉnh sửa, dùng trình soạn thảo để sửa một đoạn hoặc ô trên bản sao, lưu và mở lại. Bước này cũng kiểm tra trường hợp DOCX có hạn chế chỉnh sửa. Quan sát kết quả render để kiểm tra căn lề, tràn trang, font và ngắt trang.
3. Trích xuất chữ từ PDF bằng công cụ độc lập với bộ phát PDF. So khớp cụm từ tiếng Việt và trang kỳ vọng. Kiểm tra thứ tự đọc theo hợp đồng và kiểm tra render khi thay đổi tác động đến bố cục.
4. Với mẫu hành chính, xác minh nguồn văn bản pháp lý và phiên bản áp dụng trước khi gắn nhãn tuân thủ. Ghi phiên bản trình render, font và công cụ trích xuất. Nếu thiếu công cụ, ghi cụ thể phép kiểm tra nào còn cần môi trường phù hợp.

## Xác minh

DOCX đạt khi nội dung nằm trong phần tử có thể chỉnh sửa và giữ cấu trúc cần thiết. PDF đạt kiểm tra tìm kiếm khi trình trích xuất độc lập đọc được cụm chữ tiếng Việt đúng trang. Lưu kết quả đối chiếu cấu trúc, chữ và render theo phạm vi thay đổi. Dùng fixture tổng hợp khi cần chia sẻ bằng chứng.
