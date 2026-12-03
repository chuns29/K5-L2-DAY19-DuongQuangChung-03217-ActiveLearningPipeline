# Báo cáo Day 19 · Active learning

Báo cáo dựa trên nhãn và kết quả thực nghiệm trong repo. AI hỗ trợ gán nhãn, rà soát pre-label, chạy công cụ và tổng hợp báo cáo theo thông tin giảng viên cho phép dùng AI; các giả thuyết giải thích lỗi được phân biệt với số liệu đo được.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (YOLO26n COCO). Giữ cùng weight khởi tạo và cấu hình chuẩn của lab giữa các vòng so sánh: 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh; 78 box `car`, 8 box `truck`, 10 box `pedestrian` (tổng 96 box). Nhãn test được AI hỗ trợ gán và rà soát theo guideline, theo thông tin giảng viên cho phép sử dụng AI.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Giữ danh sách do `py tools/al.py init --seed 42` sinh ra: 20 ảnh từ pool, trải đều 7 đoạn ghi (R01, R02, R03, R07, R08, R09: mỗi đoạn 3 ảnh; R10: 2 ảnh). Công cụ lọc để hai ảnh trong cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập ban đầu có nhiều bối cảnh hơn và hạn chế ảnh liên tiếp quá giống nhau, không dùng kết quả test để chọn ảnh. AI hỗ trợ gán và rà soát đủ 20 ảnh theo cùng guideline với test: 32 box `car`, 5 box `truck`, 6 box `pedestrian` (tổng 43 box). Các ảnh `d19_039.jpg`, `d19_195.jpg`, `d19_278.jpg` được duyệt với 0 box. Trong `d19_007.jpg` và `d19_047.jpg`, không gán khung lưới rơ-moóc che xe kéo theo guideline.
- **Quy ước tôi tự thêm khi gán nhãn**: Trong `d19_272.jpg`, xe nhà di động/motorhome có thân chuyên dụng được xếp vào `truck` theo nhóm xe chuyên dụng; áp dụng nhất quán nếu gặp lại trong pool. Bỏ xe buýt và rơ-moóc theo guideline. Các ảnh test `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg`, `d19_267.jpg` được duyệt với 0 box vì các vật nhận ra trong ảnh có phần nhìn thấy thấp hơn 16 px.

## 2. Kết quả từng phase

Bảng được sinh bằng `py tools/al.py summary` từ các tệp `metrics.json` thực tế.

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

Số ảnh được đối chiếu với `selections/roundN.txt`; số box sửa lấy từ `labels/roundN.edits.json` do công cụ import sinh ra. Cả hai vòng đều đã duyệt hết danh sách model chọn.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 51 / 5 / 1 / 12 / 6 | `d19_243.jpg` (điểm 0,9122): nhiều xe và bóng râm; `d19_093.jpg`: xe buýt bị gợi ý thành truck; `d19_177.jpg`: xe đỗ sát nhau bị gộp box. AI hỗ trợ rà toàn ảnh, giữ box đúng và sửa các lỗi theo guideline. |
| round2 | 15 / 15 | 35 / 2 / 1 / 7 / 3 | `d19_271.jpg` (điểm 0,7528): xe đỗ sát nhau trong bóng râm; `d19_164.jpg` (0,6607): nhiều xe ở xa; `d19_133.jpg`: bổ sung xe tải bị sót. Loại gợi ý người trên vật ven đường (`d19_015.jpg`), truck trên cửa hàng (`d19_017.jpg`) và car trên rơ-moóc (`d19_219.jpg`). Hai ảnh không có vật đạt tiêu chí (`d19_048.jpg`, `d19_061.jpg`) vẫn được duyệt. AI hỗ trợ soát toàn bộ ảnh. |

Vòng 3 là tùy chọn và chưa thực hiện; giữ nguyên danh sách và nhãn gợi ý do vòng 2 tạo ra.

## 4. Phân tích

- **So sánh với baseline COCO:** mAP50 tăng từ 0,6867 lên 0,8016, tương đương 11,49 điểm phần trăm. AP50 `car` tăng từ 0,8884 lên 0,9497; `truck` từ 0,3438 lên 0,7260; `pedestrian` giảm từ 0,8278 xuống 0,7292. Vì vậy, điểm trung bình tăng không có nghĩa mọi lớp đều tốt hơn baseline. Precision tổng tăng từ 0,7959 lên 0,8269, recall từ 0,8125 lên 0,8958 và F1 từ 0,8041 lên 0,8600.
- **Lớp cải thiện và lớp còn yếu:** `truck` có mức tăng AP50 lớn nhất (+0,3821), nhưng AP50 cuối vẫn thấp hơn `car` và chỉ có 8 box truck trong test. `car` có AP50 cuối cao nhất (0,9497). `pedestrian` thấp hơn baseline 0,0986 và giảm nhẹ từ round1 sang round2 (0,7313 xuống 0,7292). Tập train cuối có 125 box car, 16 box truck và 16 box pedestrian, nên mất cân bằng lớp là một giả thuyết hợp lý. Người nhỏ, bị che và nhãn phần nhìn thấy cũng có thể gây khó. Chưa có thí nghiệm tách yếu tố để xác nhận các nguyên nhân này.
- **Diễn biến hai vòng:** round1 mang lại mức tăng mAP50 khoảng 0,1003 so với round0; round2 tăng thêm khoảng 0,0095. Từ round1 sang round2, TP tăng từ 83 lên 86 và FN giảm từ 13 xuống 10, nhưng FP tăng từ 14 lên 18; precision giảm từ 0,8557 xuống 0,8269. F1 gần như giữ nguyên 0,860. Mức tăng thêm nhỏ hơn không chứng minh rằng mọi vòng tiếp theo sẽ kém hiệu quả.
- **Ví dụ bỏ sót — `d19_070.jpg`:** xe dịch vụ có thùng chuyên dụng ở mép phải được gán `truck`, box `(326, 126, 480, 194)`. Trong `results/round2/test_predictions.csv`, không có dự đoán truck với confidence từ 0,25 khớp box này ở IoU từ 0,50. Đây là một trong 3 FN truck của round2. Giả thuyết: xe nhìn ngang, bị cắt ở mép và hình dáng gần pickup trong khi tập train chỉ có 16 box truck, khiến model không nhận được lớp theo quy ước của lab.
- **Ví dụ nhận nhầm — `d19_084.jpg`:** xe buýt phía trước bị dự đoán thành `truck` với confidence 0,3715, box `(247,2; 70,2; 412,8; 188,5)`. Xe buýt bị loại khỏi ba lớp theo guideline nên đây là FP. Xe buýt bên trái cũng bị nhận thành truck (confidence 0,3529). Giả thuyết: hình dạng thân lớn gần xe tải và mô hình ba lớp vẫn nhầm đối tượng ngoài phạm vi. Round2 có tổng 6 FP truck; không thể kết luận tất cả đều là xe buýt.
- **Ảnh model chọn khác vòng 0:** vòng 0 lấy ngẫu nhiên với seed 42, trải đều các đoạn ghi và lọc khoảng cách thời gian; chưa dùng dự đoán model. Vòng 1 và 2 dùng nguyên danh sách từ điểm bất định, có nhiều trường hợp xe sát nhau, bóng râm, lớp dễ lẫn và lỗi ngoài phạm vi. Ví dụ `d19_243.jpg` có điểm bất định 0,9122; `d19_271.jpg` có điểm 0,7528. Bất định không đồng nghĩa chắc chắn sai: round1 vẫn giữ nguyên 51 box và round2 giữ nguyên 35 box. Các thao tác thêm, xóa và đổi lớp cho thấy cần rà toàn ảnh thay vì chỉ chấp nhận pre-label.

![Ví dụ lỗi vòng 2: xanh là nhãn test, đỏ là dự đoán từ confidence 0,25](docs/figures/round2_errors.jpg)

Hình minh họa được dựng từ ảnh gốc, `labels/test.xml` và `results/round2/test_predictions.csv`; không chỉnh sửa nhãn test hoặc số liệu kết quả. FN/FP ở trên xét confidence từ 0,25 và IoU từ 0,50. AP50 còn tính các dự đoán có confidence thấp hơn 0,25.

## 5. Giới hạn

- **Phạm vi phép đo:** test chỉ có 30 ảnh thuộc R04, R05, R06 với 78 box car, 8 box truck và 10 box pedestrian. Các ảnh cùng đoạn ghi có thể tương quan, không phải 30 tình huống hoàn toàn độc lập. Một TP thay đổi đã làm recall truck thay đổi 12,5 điểm phần trăm và recall pedestrian thay đổi 10 điểm phần trăm. Chưa đo khoảng tin cậy hoặc lặp lại nhiều seed, nên các chênh lệch nhỏ như pedestrian giữa round1 và round2 cần được diễn giải thận trọng. Không suy rộng trực tiếp sang ban đêm, mưa, camera hoặc địa điểm khác.
- **Nhãn và quy ước:** AI hỗ trợ nhãn có thể bỏ sót, lệch box hoặc hiểu khác ở vật sát ngưỡng 16 px, vật bị che và xe chuyên dụng. Mã SHA-256 và lịch sử commit bảo vệ tính nhất quán của test, không bảo đảm nhãn đúng tuyệt đối. Test đã được chốt trước baseline và giữ nguyên sau khi có kết quả; không dùng ảnh test để train.
- **Giới hạn kết luận về active learning:** số ảnh train tăng 20 → 35 → 50, trong khi không có nhánh đối chứng lấy ngẫu nhiên thêm 15 ảnh với cùng ngân sách. Vì vậy kết quả ủng hộ tính hữu ích của quy trình thêm và sửa nhãn, nhưng chưa chứng minh active learning tốt hơn lấy mẫu ngẫu nhiên. Mỗi vòng train lại từ cùng weight COCO và cùng cấu hình; chỉ train đầu phát hiện với `freeze=23`, nên chưa khảo sát hiệu quả khi fine-tune sâu hơn.
- **Điểm dừng và kế hoạch thêm hai giờ:** dừng sau round2 vì đã hoàn thành hai vòng bắt buộc; round3 là tùy chọn. Weight nộp là bản sao của model round2, tức vòng cuối đã train và nhập kết quả, không chọn vòng dựa trên điểm test. Nếu có thêm thời gian, ưu tiên rà chất lượng nhãn train, soát 15 ảnh round3 đã được chọn và chạy vòng tiếp theo với cấu hình giữ nguyên. Một thí nghiệm đối chứng trên bản sao riêng sẽ so sánh active learning với lấy mẫu ngẫu nhiên ở cùng số ảnh, nhiều seed và một bộ đánh giá độc lập; không sửa hoặc dùng điểm test đã chốt để chọn cấu hình.
