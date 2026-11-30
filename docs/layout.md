# Mô hình bố cục

`baseline` lấy đặc trưng từ CNN tại các tâm phân bố trên ảnh, kết hợp với embedding theo vùng truy vấn để dự đoán lớp, hộp và style. Thứ tự đọc dựa trên tọa độ cạnh trên của hộp với trọng số nhỏ cho tọa độ ngang.

`improved` tạo đề xuất hộp bằng cùng CNN, rồi lấy trung bình đặc trưng ở bốn điểm bên trong đề xuất trên hai tầng của FPN. Transformer dùng sai khác tâm và log-kích thước hộp làm độ lệch attention theo từng cặp. Các đầu ra gồm hộp và lớp tinh chỉnh, ba thuộc tính style, cỡ chữ, điểm thứ tự đọc và điểm liên kết tới vùng cha hoặc gốc trang.

## Dữ liệu và dự đoán

Mỗi batch dùng ảnh `float[B,3,H,W]` và một target cho mỗi ảnh. Mỗi target dùng `boxes[N,4]` theo `xyxy` chuẩn hóa về `[0,1]`, cùng `labels[N]` lấy chỉ số trong `models.model2_layout.LAYOUT_CLASSES`. `styles[N,3]` theo thứ tự đậm, nghiêng, gạch dưới. `font_sizes[N]` biểu thị cỡ chữ theo point. `order[N]` là hạng đọc, có thể thiếu hoặc bằng nhau. Các trường tùy chọn có thể bỏ qua. Giá trị âm ở style, cỡ chữ và thứ tự đánh dấu nhãn thiếu. Với `parents[N]`, giá trị `-1` là gốc, `-2` là thiếu nhãn, giá trị không âm là chỉ số vùng cha trong cùng ảnh. Cần đặt `num_queries` ít nhất bằng số vùng của trang có nhiều nhãn nhất.

`predict()` nhận `score_threshold` và `max_detections`. Nó giữ các vùng đạt ngưỡng xác suất lớp, giới hạn số vùng theo độ tin cậy, rồi trả theo thứ tự đọc. Chỉ số `parent` tham chiếu tới vùng trong chính danh sách kết quả của trang. Với bản cải tiến, cha phải bao quanh vùng con trong sai số tọa độ 0,02 và có diện tích lớn hơn. Điều kiện diện tích giúp tránh chu trình.

## Hàm mục tiêu

Ghép một-một theo Hungarian với chi phí `5 * L1 - 2 * GIoU - p(lớp đúng)`. Mặc định phần detection gồm `CE + 5 * L1 + 2 * (1 - GIoU)`, lớp nền có trọng số 0,1. Style dùng BCE trên từng thuộc tính có nhãn. Cỡ chữ dùng Smooth L1 sau biến đổi `log1p` và chỉ tính trên các giá trị có nhãn.

Bản cải tiến cộng thêm một nửa detection loss cho các đề xuất trước tinh chỉnh, CE cho liên kết cha có nhãn và `structure_consistency_loss`. Hàm cấu trúc gồm hai thành phần:

- Với mỗi cặp con–cha đã chú thích, tính tổng độ lệch dương của bốn cạnh vùng con vượt ra khỏi hộp cha, rồi lấy trung bình theo số cặp.
- Với mỗi cặp `i, j` có hạng đọc đã biết và `i` đứng trước `j`, tính `softplus(score_i - score_j)`, rồi lấy trung bình theo số cặp.

Các hệ số trong `training_loss()` gồm `class`, `bbox`, `giou`, `style`, `font`, `parent`, `structure` và `proposal`.

Để đo đóng góp của attention hình học, giữ nguyên FPN và các đầu dự đoán rồi đặt `use_relations=False`. Để đo đóng góp của giám sát cấu trúc hoặc style, đặt `structure=0` hoặc đồng thời `style=0` và `font=0` trong trọng số loss.

## Đánh giá

mAP dùng AP nội suy 101 điểm và trung bình đều theo các lớp xuất hiện trong nhãn tham chiếu. Dự đoán được sắp theo độ tin cậy, ghép một-một với tham chiếu cùng lớp trên cùng trang tại mỗi ngưỡng IoU. mAP@50:95 lấy trung bình qua 10 ngưỡng từ 0,50 đến 0,95. IoU trung bình, style accuracy, sai số tuyệt đối cỡ chữ, pairwise reading order accuracy và parent accuracy dùng các ghép đúng tại IoU 0,50. Các trường `*_support` cho biết số thuộc tính hoặc cặp có thể đánh giá. Giá trị metric bằng 0 khi mẫu số bằng 0.
