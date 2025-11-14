"""
RAG.py
ระบบ RAG ธรรมดา ใช้เฉพาะ Ollama (bge-m3 + llama3.1:8b-instruct-q4_K_M)

สิ่งที่ต้องมีล่วงหน้า:
1) ติดตั้ง Python + pip
2) ติดตั้งไลบรารี:
   pip install ollama numpy

3) ติดตั้ง/โหลดโมเดลใน Ollama:
   ollama pull bge-m3
   ollama pull llama3.1:8b-instruct-q4_K_M

4) ต้องเปิด Ollama ให้รันอยู่ (เปิดแอป Ollama หรือรันคำสั่ง: ollama serve)

รันไฟล์นี้:
   python RAG.py
แล้วพิมพ์คำถามโต้ตอบใน Terminal ได้เลย
"""

import sys
import textwrap
from typing import List, Tuple

import numpy as np
import ollama


# =========================
# 1) ข้อมูลความรู้ (Corpus)
# =========================

# คุณสามารถแก้ข้อความชุดนี้ให้เป็นเนื้อหาที่คุณต้องการได้
INVESTMENT_CORPUS = """
การลงทุนสำหรับมือใหม่คือการเริ่มต้นวางแผนใช้เงินให้เติบโตในระยะยาว โดยต้องเข้าใจทั้งความเสี่ยงและผลตอบแทน
มือใหม่ควรรู้ก่อนว่าการไม่ลงทุนเลยก็มีความเสี่ยงเช่นกัน นั่นคือความเสี่ยงที่เงินจะถูกเงินเฟ้อกัดกินมูลค่าไปเรื่อย ๆ

ระดับความเสี่ยงของสินทรัพย์ลงทุนแบบดั้งเดิมสามารถแบ่งคร่าว ๆ ได้ดังนี้:
เงินฝากออมทรัพย์และเงินฝากประจำมีความเสี่ยงต่ำที่สุด แต่ผลตอบแทนก็มักจะต่ำกว่าการลงทุนประเภทอื่น
พันธบัตรรัฐบาลมีความเสี่ยงต่ำมาก เพราะผู้ออกตราสารคือรัฐบาล โอกาสเบี้ยวหนี้ต่ำ
พันธบัตรเอกชนหรือหุ้นกู้เอกชนมีความเสี่ยงสูงขึ้นแต่ให้ดอกเบี้ยมากกว่า
หุ้นสามัญเป็นสินทรัพย์ที่ให้โอกาสผลตอบแทนสูงในระยะยาว แต่ราคาผันผวนมาก
กองทุนรวมและกองทุนดัชนีช่วยให้มือใหม่สามารถกระจายความเสี่ยงได้ง่าย ไม่ต้องเลือกหุ้นรายตัว

กองทุนดัชนีหรือ Index Fund คือกองทุนที่เลียนแบบดัชนี เช่น SET50, SET100, S&P500 หรือ NASDAQ100
ข้อดีของกองทุนดัชนีคือค่าธรรมเนียมต่ำและกระจายความเสี่ยงในตัวเอง
สำหรับมือใหม่ หลายคนมักเริ่มต้นจากการลงทุนในกองทุนดัชนีผ่านการลงทุนแบบ DCA ทยอยซื้อทุกเดือนด้วยจำนวนเงินเท่า ๆ กัน

การเริ่มลงทุนสำหรับมือใหม่ควรเริ่มจากการตั้งเป้าหมายทางการเงินที่ชัดเจน เช่น
เก็บเงินก้อนแรก 100,000 บาท ภายใน 2 ปี
เก็บเงินดาวน์บ้านภายใน 5-10 ปี
เก็บเงินเพื่อเกษียณในอีก 20-30 ปีข้างหน้า
เมื่อมีเป้าหมายแล้วจึงมาประเมินระดับความเสี่ยงที่ตัวเองรับได้ หรือ Risk Profile ว่าเป็นแบบอนุรักษ์นิยม ปานกลาง หรือก้าวร้าว

การจัดพอร์ตการลงทุนหรือ Asset Allocation เป็นหัวใจสำคัญของการลงทุนระยะยาว
การจัดพอร์ตสำหรับคนที่รับความเสี่ยงต่ำอาจเน้นตราสารหนี้และเงินฝากมากกว่าหุ้น
เช่น 70% ตราสารหนี้และกองทุนตราสารหนี้ 20% กองทุนดัชนีหุ้นไทยหรือหุ้นโลก และ 10% หุ้นรายตัว
สำหรับคนที่รับความเสี่ยงได้สูงขึ้น อาจถือหุ้นและกองทุนหุ้นมากขึ้น เช่น 60% กองทุนหุ้นดัชนีต่างประเทศ 30% กองทุนตราสารหนี้ และ 10% ทองคำหรือสินทรัพย์ทางเลือกอื่น

DCA หรือ Dollar Cost Averaging เป็นกลยุทธ์การซื้อแบบเฉลี่ยต้นทุน
นักลงทุนจะลงทุนจำนวนเงินเท่ากันในทุกช่วงเวลา เช่น ทุกเดือนหรือทุกไตรมาส
ข้อดีของ DCA คือช่วยลดผลกระทบจากความผันผวนของราคาในระยะสั้นและช่วยให้มือใหม่มีวินัยในการลงทุน
แม้จะซื้อในบางช่วงที่ราคาสูง แต่ก็จะมีบางช่วงที่ได้ซื้อในราคาต่ำและเฉลี่ยต้นทุนลงมา

นอกจากการลงทุนในสินทรัพย์แบบดั้งเดิมแล้ว ปัจจุบันยังมีสินทรัพย์ดิจิทัลหรือคริปโตเคอร์เรนซีที่ได้รับความนิยมเพิ่มขึ้นอย่างมาก
Bitcoin หรือ BTC เป็นคริปโตเคอร์เรนซีตัวแรกของโลก ถูกมองว่าเป็นสินทรัพย์ประเภท Store of Value คล้ายทองคำดิจิทัล
Ethereum หรือ ETH เป็นแพลตฟอร์มที่รองรับการทำ Smart Contract และเป็นพื้นฐานของโลก DeFi และ NFT
นอกจากนี้ยังมีเหรียญอื่น ๆ เช่น Solana, BNB, Avalanche, รวมถึง Stablecoin เช่น USDT และ USDC

คริปโตเคอร์เรนซีจัดเป็นสินทรัพย์ความเสี่ยงสูงมาก ราคาสามารถเหวี่ยงขึ้นลงวันละ 10-30% ได้
นักลงทุนมือใหม่ที่สนใจคริปโตควรลงทุนด้วยเงินที่ยอมรับความเสี่ยงได้เท่านั้น
กลยุทธ์หนึ่งที่นิยมคือการเริ่มต้นจากเหรียญหลักเช่น Bitcoin และ Ethereum แทนที่จะไปลงทุนในเหรียญขนาดเล็กหรือเหรียญที่ไม่มีข้อมูลพื้นฐานชัดเจน

การลงทุนใน Crypto ยังมีความเสี่ยงเฉพาะด้าน เช่น ความเสี่ยงของ Exchange ถูกแฮก ความเสี่ยงของ Smart Contract Bug และความเสี่ยงจากโครงการหลอกลวงหรือ Rug Pull
ดังนั้นมือใหม่ควรศึกษาเรื่องการเก็บเหรียญใน Wallet ส่วนตัว การใช้ Hardware Wallet และการป้องกัน Private Key ไม่ให้รั่วไหล
ในแง่กลยุทธ์ พอร์ตการลงทุนของมือใหม่อาจจัดเป็น 90% สินทรัพย์แบบดั้งเดิมและ 10% คริปโต
ภายในส่วนคริปโตอาจแบ่งเป็น 70% Bitcoin 20% Ethereum และ 10% Altcoin ชั้นดี

คำศัพท์สำคัญที่มือใหม่ควรรู้ ได้แก่ Risk Profile, Asset Allocation, Diversification, DCA, Fundamental Analysis, Technical Analysis, Blockchain, Wallet, Private Key, DeFi และ Smart Contract
การเข้าใจคำเหล่านี้จะช่วยให้มองภาพรวมการลงทุนทั้งในโลกการเงินดั้งเดิมและโลกคริปโตได้ดีขึ้น
"""


# =========================
# 2) ฟังก์ชันช่วย: chunk ข้อความ
# =========================

def chunk_text(text: str, max_chars: int = 900) -> List[str]:
    """
    แบ่งข้อความยาวเป็นก้อนย่อย ๆ (chunk) เพื่อใช้สร้าง embedding
    - max_chars: จำนวนตัวอักษรสูงสุดต่อ chunk (ไม่ต้องเป๊ะมาก เอาแบบคร่าว ๆ)
    """
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: List[str] = []
    current = ""

    for p in paragraphs:
        # ถ้าเพิ่มแล้วเกิน max_chars ให้ปิด chunk ก่อน
        if len(current) + len(p) + 1 > max_chars:
            if current.strip():
                chunks.append(current.strip())
            current = p + "\n"
        else:
            current += p + "\n"

    if current.strip():
        chunks.append(current.strip())

    return chunks


# =========================
# 3) ฟังก์ชันฝังข้อความเป็นเวกเตอร์ (Embedding)
# =========================

def embed_texts(texts: List[str], model: str = "bge-m3") -> np.ndarray:
    """
    รับ list ของข้อความ แล้วเรียก Ollama embeddings (โมเดล bge-m3)
    คืนค่าเป็น numpy array ขนาด (N, D)
    """
    vectors: List[np.ndarray] = []
    for t in texts:
        res = ollama.embeddings(model=model, prompt=t)
        emb = np.array(res["embedding"], dtype="float32")
        vectors.append(emb)
    return np.vstack(vectors)


# =========================
# 4) Vector Search (cosine similarity)
# =========================

def cosine_similarity(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    """
    คำนวณ cosine similarity ระหว่างเวกเตอร์คำถาม (1, D) กับเวกเตอร์เอกสาร (N, D)
    คืนค่าเป็น array ขนาด (N,) ของคะแนน similarity
    """
    q = query_vec / (np.linalg.norm(query_vec) + 1e-8)
    d = doc_vecs / (np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-8)
    sims = d @ q
    return sims


def search_context(query: str, docs: List[str], doc_embeddings: np.ndarray, k: int = 3) -> List[Tuple[int, str, float]]:
    """
    ค้นหา context ที่ใกล้กับคำถามที่สุด k ชิ้น
    คืนค่าเป็น list ของ (index, text, similarity_score)
    """
    q_vec = embed_texts([query])[0]
    sims = cosine_similarity(q_vec, doc_embeddings)
    idx_sorted = sims.argsort()[::-1][:k]
    results: List[Tuple[int, str, float]] = []
    for i in idx_sorted:
        results.append((int(i), docs[int(i)], float(sims[int(i)])))
    return results


# =========================
# 5) ฟังก์ชัน RAG Answer (เรียก Llama ผ่าน Ollama)
# =========================

def rag_answer(question: str, docs: List[str], doc_embeddings: np.ndarray, k: int = 3) -> str:
    """
    RAG pipeline:
    1) ดึง context ที่ใกล้เคียงที่สุด k ชิ้น
    2) รวม context + คำถาม
    3) ส่งเข้าโมเดล llama3.1:8b-instruct-q4_K_M ผ่าน Ollama
    """
    contexts = search_context(question, docs, doc_embeddings, k=k)
    context_text = "\n\n---\n\n".join([c for _, c, _ in contexts])

    prompt = f"""
คุณคือผู้เชี่ยวชาญด้านการเงินและการลงทุนสำหรับมือใหม่
จงตอบคำถามโดยอิงจากข้อมูลใน [Context] ด้านล่างนี้ให้มากที่สุด
ถ้าข้อมูลไม่เพียงพอ ให้บอกก่อนว่า "ข้อมูลจาก Context ยังไม่ครอบคลุมทั้งหมด" แล้วจึงให้คำแนะนำทั่วไปเพิ่มได้

[Context]
{context_text}

[คำถามของผู้ใช้]
{question}

[คำตอบที่ต้องการ]
- ใช้ภาษาไทยที่เข้าใจง่าย
- แนะนำเป็นขั้นตอนหรือเป็นข้อ ๆ
- เน้นการลงทุนระยะยาวและการบริหารความเสี่ยง
"""

    res = ollama.generate(
    model="qwen2.5:1.5b-instruct",   # ✅ ใช้ qwen2.5 1.5B แทน llama
    prompt=prompt,
    options={
        "temperature": 0.4,
        "num_gpu": 0,                # ✅ บังคับรันบน CPU
    },
)

    return res["response"]


# =========================
# 6) main() – เตรียมทุกอย่างแล้วเปิดโหมดถาม-ตอบ
# =========================

def main():
    print("=" * 80)
    print("     RAG Demo – การลงทุนสำหรับมือใหม่ (ใช้ Ollama + Llama3.1 + bge-m3)     ")
    print("=" * 80)
    print()

    # 1) สร้าง chunks
    print("📦 กำลังตัดข้อความเป็น chunk ...")
    docs = chunk_text(INVESTMENT_CORPUS, max_chars=900)
    print(f"  → ได้ทั้งหมด {len(docs)} chunks")
    print()

    # 2) สร้าง embeddings ของทุก chunk
    print("🧠 กำลังสร้าง embeddings ด้วย bge-m3 ผ่าน Ollama ... (อาจใช้เวลาสักครู่)")
    try:
        doc_embeddings = embed_texts(docs, model="bge-m3")
    except Exception as e:
        print("❌ เกิดข้อผิดพลาดระหว่างสร้าง embeddings")
        print("   ตรวจสอบว่า Ollama กำลังรันอยู่และโมเดล bge-m3 ถูก pull แล้ว")
        print("   ตัวอย่างคำสั่ง:")
        print("      ollama pull bge-m3")
        print()
        print("รายละเอียด error:", e)
        sys.exit(1)

    print("✅ สร้าง embeddings สำเร็จ!")
    print(f"   รูปทรงเวกเตอร์: {doc_embeddings.shape}")
    print()

    # 3) วน loop ให้ผู้ใช้ถามคำถาม
    print("เริ่มโหมดถาม-ตอบ RAG แล้ว ✨")
    print("พิมพ์คำถามเกี่ยวกับการลงทุน / กองทุนดัชนี / DCA / คริปโต สำหรับมือใหม่ได้เลย")
    print("พิมพ์ 'exit' หรือ 'quit' เพื่อออกจากโปรแกรม")
    print()

    while True:
        try:
            question = input("❓ คำถาม: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 ออกจากโปรแกรม")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            print("👋 ออกจากโปรแกรม")
            break

        print("\n🤖 กำลังคิดคำตอบจากคลังความรู้ + Llama3.1 ...\n")
        try:
            answer = rag_answer(question, docs, doc_embeddings, k=3)
        except Exception as e:
            print("❌ เกิดข้อผิดพลาดระหว่างเรียก Llama ผ่าน Ollama")
            print("   ตรวจสอบว่า:")
            print("   - แอป Ollama กำลังเปิดอยู่")
            print("   - โมเดล llama3.1:8b-instruct-q4_K_M ถูก pull แล้ว (ollama pull llama3.1:8b-instruct-q4_K_M)")
            print("รายละเอียด error:", e)
            print()
            continue

        print(textwrap.fill(answer, width=90))
        print("\n" + "-" * 80 + "\n")


if __name__ == "__main__":
    main()
