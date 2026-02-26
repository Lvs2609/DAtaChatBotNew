# llm_config.py
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()

def get_llm():
    """Khởi tạo và trả về một mô hình LLM sử dụng Groq API."""
    # Kiểm tra biến môi trường GROQ_API_KEY
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("❌ GROQ_API_KEY không được thiết lập. Vui lòng thêm vào file .env.")

    try:
        # Khởi tạo LLM với ChatGroq
        llm = ChatGroq(
            api_key=groq_api_key,
            model="llama-3.3-70b-versatile",  # Mô hình LLaMA3 8B, context length 8192
            temperature=0.1,         # Nhiệt độ thấp để phản hồi chính xác
            max_tokens=1000          # Số token tối đa cho phản hồi
        )
        print("✅ Đã khởi tạo LLM thành công với mô hình: llama3-70b-8192")
        return llm
    except Exception as e:
        print(f"❌ Lỗi khi khởi tạo LLM: {e}")
        raise

if __name__ == "__main__":
    print("🚀 Kiểm tra khởi tạo LLM...")
    try:
        llm = get_llm()
        # Kiểm tra LLM bằng cách gửi một câu hỏi đơn giản
        print("\n📝 Kiểm tra phản hồi từ LLM...")
        response = llm.invoke("Xin chào, bạn là ai?")
        print("Phản hồi từ LLM:")
        print(response.content)
    except Exception as e:
        print(f"❌ Lỗi khi kiểm tra LLM: {e}")
    print("🎉 Hoàn tất kiểm tra!")