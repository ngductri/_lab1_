# Ngày 1 — Bài Tập & Phản Ánh
## Nền Tảng LLM API | Phiếu Thực Hành

**Thời lượng:** 1:30 giờ  
**Cấu trúc:** Lập trình cốt lõi (60 phút) → Bài tập mở rộng (30 phút)

---

## Phần 1 — Lập Trình Cốt Lõi (0:00–1:00)

Chạy các ví dụ trong Google Colab tại: https://colab.research.google.com/drive/172zCiXpLr1FEXMRCAbmZoqTrKiSkUERm?usp=sharing

Triển khai tất cả TODO trong `template.py`. Chạy `pytest tests/` để kiểm tra tiến độ.

**Điểm kiểm tra:** Sau khi hoàn thành 4 nhiệm vụ, chạy:
```bash
python template.py
```
Bạn sẽ thấy output so sánh phản hồi của GPT-4o và GPT-4o-mini.

---

## Phần 2 — Bài Tập Mở Rộng (1:00–1:30)

### Bài tập 2.1 — Độ Nhạy Của Temperature
Gọi `call_openai` với các giá trị temperature 0.0, 0.5, 1.0 và 1.5 sử dụng prompt **"Hãy kể cho tôi một sự thật thú vị về Việt Nam."**

**Bạn nhận thấy quy luật gì qua bốn phản hồi?** (2–3 câu)
> *Thông qua 4 phản hồi, em thấy khi tham số temperature càng tăng thì cách lựa chọn từ ngữ của model càng trở nên đa dạng, ngẫu nhiên và mang sắc thái biểu cảm mạnh hơn. Ví dụ với temp=0.0 thì chỉ là 'một sự thật thú vị và tự hào...' tức là model chỉ đang nhắc lại câu hỏi, với temp=0.5 thì chữ nghĩa càng đa dạng hơn với 'có rất nhiều sự thật...'., Đặc biệt, với temp=1.5 thì model đã biết thêm những động từ mạnh như 'cực kì', 'đáng tụ hào'*

**Bạn sẽ đặt temperature bao nhiêu cho chatbot hỗ trợ khách hàng, và tại sao?**
> *Temperature thể hiện sự sáng tạo của model trong việc sinh văn bản nên tùy theo trường hợp em sẽ đặt cho hợp lý nhưng em sẽ thử đặt từ thấp lên cao. Nếu như khách hàng cần những thông tin bám sát vào câu hỏi thì em nghĩ sẽ đặt từ [0.0, 0.3] vì trong khoảng này model sẽ vẫn giữ được sự chặt chẽ so với thông tin không tô màu thêm thông tin, cho phép câu văn tự nhiên nhưng vẫn giữ được khuôn khổ của việc chính xác. Còn nếu khách hàng yêu cầu đòi hỏi sự sáng tạo trong lời văn hay cần những tư vấn tự nhiên gần gũi hơn thì em sẽ đặt từ khoảng [0.5, 1.0+] vì trong khoảng này AI bắt đầu sáng tạo thêm cho thêm những động từ mạnh hay những cảm xúc để tăng thêm hương vị cho người đọc, nhưng nếu đọc quá cao thì nguy cơ mô hình bị 'ảo giác' khá là cao vì sự sáng tạo đôi khi lại trở thành những lời bịa đặt gây hiểu nhầm trong việc đính chính thông tin.*

---

### Bài tập 2.2 — Đánh Đổi Chi Phí
Xem xét kịch bản: 10.000 người dùng hoạt động mỗi ngày, mỗi người thực hiện 3 lần gọi API, mỗi lần trung bình ~350 token.

**Ước tính xem GPT-4o đắt hơn GPT-4o-mini bao nhiêu lần cho workload này:**
> *Như OpenAI có thông báo thì GPT-4o-mini với phần input tokens là $0.15 cho mỗi 1M tokens trong khi đó GPT-4o tận $2.50. Với output tokens thì GPT-4o-mini chỉ có $0.60 cho mỗi 1M tokens và $10.00 cho GPT-4o. Mình có tổng token sẽ là 10k người x 3 lượt x 350 token bằng 10,5 triệu token. Giờ mình giả định là 50% input và 50% output (tương đương 5.25 triệu tokens input và 5.25 triệu tokens) thì khi nhân và tổng lại thì tổng cộng chi phí bỏ ra cho GPT-4o sẽ là ~$65.63/ ngày và đắt gấp ~16.7 lần so với GPT-4o-mini là ~3.94/ ngày*

**Mô tả một trường hợp mà chi phí cao hơn của GPT-4o là xứng đáng, và một trường hợp GPT-4o-mini là lựa chọn tốt hơn:**
> *Em nghĩ nên chọn GPT-4o cho các tác vụ phức tạp, rủi ro cao đòi hỏi tư duy logic sâu (như phân tích hợp đồng pháp lý hay rà soát lỗi code), vì sự chính xác vượt trội của nó hoàn toàn xứng đáng với mức phí cao. Ngược lại, GPT-4o-mini là giải pháp hoàn hảo để tối ưu chi phí cho các công việc cơ bản nhưng có khối lượng dữ liệu khổng lồ (như tự động phân loại hàng chục ngàn bình luận đánh giá của khách hàng mỗi ngày).*

---

### Bài tập 2.3 — Trải Nghiệm Người Dùng với Streaming
**Streaming quan trọng nhất trong trường hợp nào, và khi nào thì non-streaming lại phù hợp hơn?** (1 đoạn văn)
> *Streaming sẽ quan trọng cho các ứng dụng tương tác trực tiếp (như chatbot) vì nó hiển thị văn bản ngay khi vừa tạo ra, giúp loại bỏ cảm giác sốt ruột và giảm latency cho người dùng. Ngược lại, non-streaming phù hợp hơn cho các tác vụ phân tích dữ liệu hàng loạt hoặc khi hệ thống cần phản hồi dưới dạng cấu trúc hoàn chỉnh (như JSON) để đảm bảo tính toàn vẹn của dữ liệu trước khi chuyển sang bước xử lý tiếp theo của phần mềm.*


## Danh Sách Kiểm Tra Nộp Bài
- [ ] Tất cả tests pass: `pytest tests/ -v`
- [ ] `call_openai` đã triển khai và kiểm thử
- [ ] `call_openai_mini` đã triển khai và kiểm thử
- [ ] `compare_models` đã triển khai và kiểm thử
- [ ] `streaming_chatbot` đã triển khai và kiểm thử
- [ ] `retry_with_backoff` đã triển khai và kiểm thử
- [ ] `batch_compare` đã triển khai và kiểm thử
- [ ] `format_comparison_table` đã triển khai và kiểm thử
- [ ] `exercises.md` đã điền đầy đủ
- [ ] Sao chép bài làm vào folder `solution` và đặt tên theo quy định 
