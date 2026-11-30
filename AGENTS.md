# VN-Doc2Docx — hướng dẫn làm việc

## Bắt đầu và bàn giao phiên

1. Làm việc trong thư mục gốc do người dùng chỉ định. Chạy `git status --short --branch` trước khi sửa. Nếu có commit, đối chiếu nhánh và HEAD với [PROGRESS.md](PROGRESS.md).
2. Đọc phần bàn giao mới nhất trong [PROGRESS.md](PROGRESS.md), rồi mở phần liên quan trong [PLANS.md](PLANS.md), [KNOWN_ISSUES.md](KNOWN_ISSUES.md) hoặc [DECISIONS.md](DECISIONS.md). Dùng [ARCHITECTURE.md](ARCHITECTURE.md) để xác định biên module. Xác minh các ghi chép với tệp hiện có.
3. Xác định tiêu chí nghiệm thu và thực hiện các bước trong phạm vi được giao. Với tác vụ nhiều bước, cập nhật một kế hoạch có sẵn trong [PLANS.md](PLANS.md) hoặc đặt liên kết tới kế hoạch chi tiết tại đó.
4. Trước khi bàn giao, review thay đổi, chạy kiểm tra liên quan trong môi trường đích khi có thể và đọc kết quả. Cập nhật [PROGRESS.md](PROGRESS.md) với việc đã xong, việc còn lại, bằng chứng và một bước tiếp theo cụ thể. Ghi kết quả thực tế vào [TEST_REPORT.md](TEST_REPORT.md), quyết định bền vững vào [DECISIONS.md], blocker kéo dài vào [KNOWN_ISSUES.md] và trạng thái mốc vào [ROADMAP.md](ROADMAP.md) khi có thay đổi tương ứng.
5. Khởi chạy `codex` trong thư mục gốc để bắt đầu phiên mới hoặc `codex resume --last` để nối lại phiên CLI trong thư mục đó. Khi chuyển máy hoặc phiên cũ không có, dùng các tệp bàn giao trong workspace.

Trao đổi bằng tiếng Việt trừ khi người dùng yêu cầu khác. Báo chính xác tệp đã đổi, lệnh thực sự chạy, kết quả và giới hạn. Giữ thay đổi có sẵn của người dùng. Duy trì tương thích khi phù hợp. Sao lưu dữ liệu trước migration rủi ro. Thao tác phá huỷ dữ liệu cần uỷ quyền rõ ràng. Chỉ push khi người dùng yêu cầu.

Đặt ảnh/tài liệu thật trong `inputs/` hoặc `data/private/`, đầu ra trong `outputs/`, dataset và weight trong thư mục đã ignore. Fixture chia sẻ cần là dữ liệu tổng hợp hoặc dữ liệu có quyền sử dụng và đã được rà soát. Giữ bí mật trong cơ chế cấu hình cục bộ.

## Phối hợp skill

Chỉ mở skill phù hợp với bước hiện tại. Kiểm tra CLI, plugin hoặc skill có mặt trước khi dựa vào chúng. Yêu cầu của người dùng, hợp đồng khoa học và tiêu chí nghiệm thu chi phối lựa chọn workflow.

| Khi nào | Cách dùng |
|---|---|
| Tính năng hoặc thay đổi hành vi | Superpowers `brainstorming` cho quyết định thiết kế. Dùng `writing-plans` và `executing-plans` khi tác vụ có nhiều bước. Giữ sửa đổi nhỏ gọn. |
| Lỗi hoặc kết quả bất thường | Superpowers `systematic-debugging`. Tái hiện, truy vết qua ranh giới các stage, xác minh nguyên nhân, rồi sửa. |
| Tính năng hoặc bugfix có hành vi kiểm thử được | Superpowers `test-driven-development`. Thấy regression test thất bại đúng nguyên nhân trước khi sửa và chạy lại sau khi sửa. |
| Review và bàn giao | Superpowers `requesting-code-review` khi phù hợp, rồi `verification-before-completion` cho mọi khẳng định hoàn tất. Có thể review trực tiếp nếu không có agent độc lập. Chỉ phân công song song cho việc độc lập và khi được phép. |
| Chọn cách triển khai | Ponytail để tái sử dụng và chọn phương án nhỏ nhất đáp ứng đầy đủ chức năng, độ chính xác, an toàn, khả năng tái lập và test cần thiết. |
| Thiết kế hoặc kiểm tra giao diện | UI UX Pro Max cho khả năng tiếp cận, bố cục responsive và nhất quán. |
| Thay đổi IR, layout, OCR, bảng hoặc thứ tự trang | `$vn-docx-pipeline-ir`. |
| Dataset, huấn luyện, benchmark, lỗi sai metric | `$vn-docx-evaluation`. |
| DOCX chỉnh sửa được hoặc PDF tìm kiếm được | `$vn-docx-export`. |
| Tạo hoặc cập nhật workflow tái sử dụng | Skill-creator cho skill dưới `.agents/skills/`. Dùng [báo cáo kiểm tra](TEST_REPORT.md) để biết công cụ xác minh hiện có. |

## Graphify

- Nếu `graphify-out/graph.json` có sẵn, chạy `graphify query "<câu hỏi>"` trước lần đầu grep, search hoặc đọc source khi khảo sát codebase. Đặt quy tắc này trong prompt của mọi subagent khảo sát mã. Có thể dùng `graphify path`, `graphify explain` hoặc `graphify section` để thu hẹp phạm vi. Dùng `graphify-out/wiki/index.md` nếu có, và chỉ đọc báo cáo graph khi cần tổng quan hoặc truy vấn thiếu ngữ cảnh. Đối chiếu phát hiện quan trọng với khai báo, caller và test trong source. Bỏ qua thứ tự tra cứu nếu nhiệm vụ là sửa graph lỗi hoặc người dùng yêu cầu bỏ qua.
- Khi người dùng gọi `/graphify`, mở bản skill repo ở `.codex/skills/graphify/SKILL.md` trước. Máy này còn có một bản user cùng tên.
- Chạy `graphify update .` sau thay đổi mã, kiến trúc hoặc tài liệu được lập chỉ mục. Bản 0.9.123 hỗ trợ AST cho code và cấu trúc Markdown qua lệnh này. Kiểm tra phạm vi trong [.graphifyignore](.graphifyignore) trước rebuild. Giữ dữ liệu riêng, bí mật, checkpoint, dependency đã cài và đầu ra sinh tự động ngoài corpus. Hook hiện có là no-op ở bản đã kiểm tra. Phiên làm việc chịu trách nhiệm cập nhật graph.
- Graph JSON được sinh lại toàn bộ. Review nguồn và thay đổi phạm vi khi có diff lớn.

## Nguyên tắc dự án

VN-Doc2Docx tái dựng tài liệu tiếng Việt trên máy cục bộ. Giữ pipeline layout-first theo [kiến trúc](ARCHITECTURE.md) và dùng IR Pydantic có kiểu giữa các stage. Tách inference, training và evaluation. Dùng ba mô hình PyTorch độc lập theo mục tiêu đã chốt trong [DECISIONS.md](DECISIONS.md). Ưu tiên kiến trúc nhẹ, độ trung thực văn bản, khả năng tái lập và latency đo được. Kiểm tra bằng fixture tiếng Việt rõ nguồn và ghi riêng kết quả tổng hợp, chạy mô hình thật và benchmark trên dữ liệu thật. Tham khảo [RESEARCH.md](RESEARCH.md) cho phương pháp và cách thiết kế thí nghiệm.
