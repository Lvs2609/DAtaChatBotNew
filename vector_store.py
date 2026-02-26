from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams, PointStruct
import os
from dotenv import load_dotenv
from embeddings import EmbeddingHandler

load_dotenv()

class VectorStore:
    def __init__(self, collection_name="ictu_handbook"):
        self.client = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
            timeout=60  
        )
        self.collection_name = collection_name
        self.vector_size = 768 

    def create_collection(self):
        """Tạo hoặc tái tạo collection trong Qdrant."""
        try:
            # Kiểm tra xem collection đã tồn tại chưa
            if self.client.collection_exists(collection_name=self.collection_name):
                print(f"Collection {self.collection_name} đã tồn tại. Xóa và tạo lại...")
                self.client.delete_collection(collection_name=self.collection_name)
            
            # Tạo collection mới
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE
                )
            )
            print(f"✅ Đã tạo collection {self.collection_name} thành công với vector_size = {self.vector_size}.")
        except Exception as e:
            print(f"❌ Lỗi khi tạo collection: {e}")
            raise

    def upsert_vectors(self, texts, embeddings, metadata, batch_size=100):
        """Lưu trữ vectors vào Qdrant theo batch."""
        if embeddings is None or len(embeddings) == 0:
            print("❌ Không có embeddings để lưu trữ.")
            return
        
        try:
            # Kiểm tra kích thước của embedding đầu tiên
            if embeddings is not None and len(embeddings) > 0:
                print(f"Kích thước của embedding đầu tiên: {len(embeddings[0])} chiều.")

            # Chia dữ liệu thành các batch
            total_vectors = len(embeddings)
            for start_idx in range(0, total_vectors, batch_size):
                end_idx = min(start_idx + batch_size, total_vectors)
                batch_texts = texts[start_idx:end_idx]
                batch_embeddings = embeddings[start_idx:end_idx]
                batch_metadata = metadata[start_idx:end_idx]

                # Tạo points cho batch hiện tại
                points = [
                    PointStruct(
                        id=idx,
                        vector=embedding.tolist(),
                        payload={"text": text, "metadata": meta}
                    )
                    for idx, (text, embedding, meta) in enumerate(zip(batch_texts, batch_embeddings, batch_metadata), start=start_idx)
                ]

                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points
                )
                print(f"✅ Đã lưu trữ batch {start_idx // batch_size + 1}: {len(points)} vectors (từ {start_idx} đến {end_idx - 1}).")

            print(f"✅ Đã lưu trữ toàn bộ {total_vectors} vectors vào Qdrant thành công.")
            if total_vectors > 0:
                print("\nMẫu vector đầu tiên đã lưu trữ:")
                print(f"ID: 4")
                print(f"Text: {texts[30][:100]}...")  
                print(f"Metadata: {metadata[30]}")
        except Exception as e:
            print(f"❌ Lỗi khi lưu trữ vectors: {e}")
            raise

    def search(self, query_embedding, top_k=5):
        """Tìm kiếm vectors trong Qdrant."""
        try:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding.tolist(),
                limit=top_k
            )
            print(f"✅ Tìm kiếm thành công. Tìm thấy {len(results)} kết quả.")
            return results
        except Exception as e:
            print(f"❌ Lỗi khi tìm kiếm: {e}")
            return []

    def get_all_documents(self, limit=1000):
        """Lấy tất cả documents từ Qdrant collection."""
        try:
            all_points = []
            offset = None
            
            while True:
                # Scroll through all points in collection
                result = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=limit,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False  # Không cần vectors, chỉ cần payload
                )
                
                points, next_offset = result
                
                if not points:
                    break
                    
                all_points.extend(points)
                
                # Nếu offset là None hoặc không còn data, dừng loop
                if next_offset is None:
                    break
                    
                offset = next_offset
            
            print(f"✅ Đã lấy {len(all_points)} documents từ Qdrant")
            
            # Trả về danh sách documents
            documents = []
            for point in all_points:
                documents.append({
                    'id': point.id,
                    'text': point.payload.get('text', ''),
                    'metadata': point.payload.get('metadata', {})
                })
            
            return documents
            
        except Exception as e:
            print(f"❌ Lỗi khi lấy documents: {e}")
            return []

    def get_collection_info(self):
        """Lấy thông tin về collection."""
        try:
            info = self.client.get_collection(collection_name=self.collection_name)
            print(f"📊 Thông tin collection '{self.collection_name}':")
            print(f"   - Số lượng vectors: {info.points_count}")
            print(f"   - Vector size: {info.config.params.vectors.size}")
            print(f"   - Distance metric: {info.config.params.vectors.distance}")
            return info
        except Exception as e:
            print(f"❌ Lỗi khi lấy thông tin collection: {e}")
            return None

if __name__ == "__main__":
    print("🚀 Bắt đầu chương trình lưu trữ vectors vào Qdrant...")
    
    json_file_path = os.path.join('data', 'split_datanew.json')
    output_file_path = 'embeddings_data.pkl'

    handler = EmbeddingHandler()
    if os.path.exists(output_file_path):
        print("📂 Tải embeddings từ file đã lưu...")
        texts, embeddings, data = handler.load_saved_embeddings(output_file_path)
    else:
        print("🛠️ Tạo embeddings mới...")
        texts, embeddings, data = handler.process_handbook(json_file_path, output_file_path)
    
    if embeddings is None or len(embeddings) == 0:
        print("❌ Không có embeddings để lưu trữ. Thoát chương trình.")
        exit()

    print(f"📊 Tổng số embeddings: {len(embeddings)}")
    if len(embeddings) > 0:
        print(f"Kích thước của embedding đầu tiên: {len(embeddings[0])} chiều.")

    store = VectorStore()
    store.create_collection()
    store.upsert_vectors(texts, embeddings, data, batch_size=100)

    # Test get_all_documents
    print("\n" + "="*70)
    print("🧪 Testing get_all_documents()...")
    print("="*70)
    all_docs = store.get_all_documents()
    print(f"✅ Đã lấy {len(all_docs)} documents")
    if len(all_docs) > 0:
        print(f"\n📄 Sample document:")
        print(f"   ID: {all_docs[0]['id']}")
        print(f"   Text: {all_docs[0]['text'][:100]}...")
        print(f"   Metadata: {all_docs[0]['metadata']}")

    # Get collection info
    print("\n" + "="*70)
    store.get_collection_info()

    print("\n🎉 Hoàn tất chương trình!")