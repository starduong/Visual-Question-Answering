import json
import torch
import argparse
from pathlib import Path
from PIL import Image
import torchvision.transforms as T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Import model VQAModelV4 từ file model.py đã tạo
from model import VQAModelV4

# Định nghĩa ANSWER_VOCAB như trong quá trình train
ANSWER_VOCAB = (
    [str(d) for d in range(10)]
    + [
        "top-left", "top-center", "top-right",
        "center-left", "center", "center-right",
        "bottom-left", "bottom-center", "bottom-right",
    ]
    + ["yes", "no", "empty"]
)
ANSWER2IDX = {a: i for i, a in enumerate(ANSWER_VOCAB)}
IDX2ANSWER = {i: a for a, i in ANSWER2IDX.items()}
NUM_ANSWERS = len(ANSWER_VOCAB)

class VQAInference:
    def __init__(self, checkpoint_dir: str = "checkpoints_v4", max_q_len: int = 16):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[*] Khởi tạo model trên thiết bị: {self.device}")
        
        self.max_q_len = max_q_len
        self.checkpoint_dir = Path(checkpoint_dir)
        
        # 1. Load từ vựng câu hỏi (vocab.json)
        vocab_path = self.checkpoint_dir / "vocab.json"
        if not vocab_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file từ vựng tại {vocab_path}")
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.word2idx = json.load(f)
        
        # 2. Khởi tạo model
        vocab_size = len(self.word2idx)
        self.model = VQAModelV4(vocab_size=vocab_size, num_answers=NUM_ANSWERS).to(self.device)
        
        # 3. Load weights từ best_model.pt
        model_path = self.checkpoint_dir / "best_model.pt"
        if not model_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file weights tại {model_path}")
        
        print(f"[*] Đang tải weights từ {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # Xử lý trường hợp load state dict từ checkpoint có chứa nhiều thông tin (epoch, optimizer,...)
        if "model" in checkpoint:
            self.model.load_state_dict(checkpoint["model"])
        else:
            self.model.load_state_dict(checkpoint)
            
        self.model.eval()
        
        # 4. Định nghĩa transforms cho ảnh
        self.transform = T.Compose([
            T.Resize((150, 150)), # Resize để đảm bảo ảnh đúng kích thước (như lúc train)
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ])
        print("[*] Model đã được tải thành công!\n")

    def encode_question(self, question: str) -> torch.Tensor:
        """Mã hóa câu hỏi text thành tensor IDs."""
        unk = self.word2idx.get("<UNK>", 1)
        pad = self.word2idx.get("<PAD>", 0)
        words = question.lower().split()
        ids = [self.word2idx.get(w, unk) for w in words]
        ids = ids[:self.max_q_len]
        ids += [pad] * (self.max_q_len - len(ids))
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(self.device)

    def process_image(self, image_path: str) -> torch.Tensor:
        """Đọc và xử lý ảnh đầu vào."""
        img = Image.open(image_path).convert("L") # Ảnh dataset là đen trắng (Grayscale)
        img_t = self.transform(img)
        return img_t.unsqueeze(0).to(self.device)

    def predict(self, image_path: str, questions: list):
        """Inference cho 1 ảnh và danh sách các câu hỏi."""
        if not Path(image_path).exists():
            print(f"[!] Lỗi: Không tìm thấy ảnh tại {image_path}")
            return
            
        # Hiển thị ảnh trực quan
        try:
            img = Image.open(image_path)
            plt.imshow(img, cmap="gray")
            plt.axis('off')
            plt.title("Input Image")
            plt.show(block=False)
            plt.pause(2) # Hiển thị ảnh trong 2 giây
            plt.close()
        except Exception as e:
            print(f"Không thể hiển thị ảnh do lỗi: {e}")
        
        img_t = self.process_image(image_path)
        
        print(f"--- KẾT QUẢ DỰ ĐOÁN ---")
        print(f"Ảnh đầu vào: {image_path}")
        for q in questions:
            q_t = self.encode_question(q)
            with torch.no_grad():
                logits = self.model(img_t, q_t)
                preds = logits.argmax(dim=-1).item()
                confidence = torch.softmax(logits, dim=-1).max().item()
                
                answer = IDX2ANSWER.get(preds, "Unknown")
                print(f" - Câu hỏi: '{q}'")
                print(f"   => Trả lời: {answer} (Độ tự tin: {confidence:.2%})")
        print("-----------------------\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference cho VQA Model V4")
    parser.add_argument("--image", type=str, help="Đường dẫn đến ảnh cần inference")
    parser.add_argument("--questions", type=str, nargs='+', help="Danh sách các câu hỏi, mỗi câu trong dấu nháy kép")
    args = parser.parse_args()

    # Mặc định sử dụng thư mục checkpoints_v4
    try:
        inferencer = VQAInference(checkpoint_dir="checkpoints_v4")
        
        if args.image and args.questions:
            # Nếu người dùng truyền arg từ dòng lệnh
            inferencer.predict(args.image, args.questions)
        else:
            print("[!] Chạy kịch bản mẫu với ảnh giả lập do không có argument ảnh được cung cấp...")
            
            # Tạo 1 ảnh đen để test model
            dummy_image_path = "dummy_test_image.png"
            dummy_img = Image.new('L', (150, 150), color=0)
            dummy_img.save(dummy_image_path)
            
            sample_questions = [
                "what is the digit at the top-left ?",
                "is there a digit 5 ?",
                "how many digits are there in the image ?"
            ]
            
            inferencer.predict(dummy_image_path, sample_questions)
            
            # Xóa ảnh giả lập
            Path(dummy_image_path).unlink()
            
            print("[MẸO] Bạn có thể test trực tiếp bằng lệnh command line:")
            print('python inference.py --image "duong_dan_anh.png" --questions "is there a digit 2 ?" "what is the number at the center ?"')
            
    except Exception as e:
        print(f"[!] Đã xảy ra lỗi trong quá trình khởi tạo model: {e}")
