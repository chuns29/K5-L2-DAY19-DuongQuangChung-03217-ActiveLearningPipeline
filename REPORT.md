# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (YOLO26n COCO). Giữ cùng weight khởi tạo và cấu hình chuẩn của lab giữa các vòng so sánh: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh; 78 box `car`, 8 box `truck`, 10 box `pedestrian` (tổng 96 box). Nhãn test được AI hỗ trợ gán và rà soát theo guideline, theo thông tin giảng viên cho phép sử dụng AI.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Giữ danh sách do `py tools/al.py init --seed 42` sinh ra: 20 ảnh từ pool, trải đều 7 đoạn ghi (R01, R02, R03, R07, R08, R09: mỗi đoạn 3 ảnh; R10: 2 ảnh). Công cụ lọc để hai ảnh trong cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập ban đầu có nhiều bối cảnh hơn và hạn chế ảnh liên tiếp quá giống nhau, không dùng kết quả test để chọn ảnh. AI hỗ trợ gán và rà soát đủ 20 ảnh theo cùng guideline với test: 32 box `car`, 5 box `truck`, 6 box `pedestrian` (tổng 43 box). Các ảnh `d19_039.jpg`, `d19_195.jpg`, `d19_278.jpg` được duyệt với 0 box. Trong `d19_007.jpg` và `d19_047.jpg`, không gán khung lưới rơ-moóc che xe kéo theo guideline.
- **Quy ước tôi tự thêm khi gán nhãn**: Trong `d19_272.jpg`, xe nhà di động/motorhome có thân chuyên dụng được xếp vào `truck` theo nhóm xe chuyên dụng; áp dụng nhất quán nếu gặp lại trong pool. Bỏ xe buýt và rơ-moóc theo guideline. Các ảnh test `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg` được duyệt với 0 box vì các vật nhận ra trong ảnh có phần nhìn thấy thấp hơn 16 px.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.687 | 0.796 | 0.812 | 0.804 | 0.888 | 0.344 | 0.828 |
| round0 | 20 | 0.692 | 0.862 | 0.781 | 0.820 | 0.917 | 0.496 | 0.662 |
| round1 | 35 | 0.792 | 0.856 | 0.865 | 0.860 | 0.942 | 0.704 | 0.731 |
| round2 | 50 | 0.802 | 0.827 | 0.896 | 0.860 | 0.950 | 0.726 | 0.729 |

Các phase chạy trên GPU T4 của Colab, cùng bộ test đã chốt và cùng cấu hình. Nguồn chạy: baseline/round0 từ commit `e76eb676d492960fa51955c3b27cd67681152dfb`; round1 từ `8a50a9c4463d2c6ce0662e120f0749d2db6745f8`; round2 từ `5795823a2914607e025778c0a4fcc84a8cb6b3cb`. Đã tải và nhập đủ ba ZIP kết quả. Mỗi vòng active learning dùng đúng 15 ảnh model chọn. Đã giữ danh sách và pre-label của 15 ảnh round3 do round2 sinh ra; chưa thực hiện vòng 3 tự chọn.

Từ round1 sang round2, mAP50 và recall tăng, precision giảm; AP50 pedestrian giảm nhẹ từ 0,731 xuống 0,729. Giữ nguyên số liệu thực tế, không thay đổi test hoặc chọn lại cấu hình theo kết quả test.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 51 / 5 / 1 / 12 / 6 | `d19_243.jpg` (điểm 0,9122): nhiều xe và bóng râm; `d19_093.jpg`: xe buýt bị gợi ý thành truck; `d19_177.jpg`: xe đỗ sát nhau bị gộp box. AI hỗ trợ rà toàn ảnh, giữ box đúng và sửa các lỗi theo guideline. |
| round2 | 15 / 15 | 35 / 2 / 1 / 7 / 3 | `d19_271.jpg` (điểm 0,7528): xe đỗ sát nhau trong bóng râm; `d19_164.jpg` (0,6607): nhiều xe ở xa; `d19_133.jpg`: bổ sung xe tải bị sót. Loại gợi ý người trên vật ven đường (`d19_015.jpg`), truck trên cửa hàng (`d19_017.jpg`) và car trên rơ-moóc (`d19_219.jpg`). Hai ảnh không có vật đạt tiêu chí (`d19_048.jpg`, `d19_061.jpg`) vẫn được duyệt. AI hỗ trợ soát toàn bộ ảnh. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) …
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? …
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) …
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? …

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? …
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? …
