
from embeddings import EmbeddingHandler
from vector_store import VectorStore
from llm_config import get_llm
from keywords import KEYWORDS
import re
import math
from typing import List, Dict, Tuple
from dataclasses import dataclass
from collections import defaultdict

@dataclass
class SearchResult:
    """Kết quả search với metadata đầy đủ"""
    id: str
    text: str
    score: float
    metadata: Dict
    source: str = 'vector' 


class BM25Searcher:
    """BM25 algorithm cho keyword search"""
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_freqs = defaultdict(int)
        self.doc_lengths = {}
        self.avg_doc_length = 0
        self.documents = []
        self.idf_cache = {}
        self.indexed = False
        
    def index_documents(self, documents: List[Dict]):
        """Index documents cho BM25"""
        if not documents:
            print("⚠️  No documents to index for BM25")
            return
            
        self.documents = documents
        total_length = 0
        
        # Tính document frequencies
        for doc in documents:
            doc_id = doc.get('id', str(id(doc)))
            text = doc.get('text', '')
            tokens = self._tokenize(text)
            
            self.doc_lengths[doc_id] = len(tokens)
            total_length += len(tokens)
            
            
            unique_tokens = set(tokens)
            for token in unique_tokens:
                self.doc_freqs[token] += 1
        
        self.avg_doc_length = total_length / len(documents) if documents else 0
        
        
        N = len(documents)
        for term, df in self.doc_freqs.items():
            self.idf_cache[term] = math.log((N - df + 0.5) / (df + 0.5) + 1)
        
        self.indexed = True
        print(f"✅ BM25 indexed {len(documents)} documents")
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize Vietnamese text"""
        text = re.sub(r'[^\w\sáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ]', ' ', text.lower())
        tokens = [t for t in text.split() if len(t) > 1]
        return tokens
    
    def search(self, query: str, top_k: int = 20) -> List[SearchResult]:
        """Search với BM25"""
        if not self.indexed:
            return []
            
        query_tokens = self._tokenize(query.lower())
        if not query_tokens:
            return []
        
        scores = {}
        
        for doc in self.documents:
            doc_id = doc.get('id', str(id(doc)))
            text = doc.get('text', '')
            tokens = self._tokenize(text)
            
            term_freqs = defaultdict(int)
            for token in tokens:
                term_freqs[token] += 1
            
            # Tính BM25 score
            score = 0
            doc_length = self.doc_lengths.get(doc_id, 0)
            
            for term in query_tokens:
                if term not in term_freqs:
                    continue
                
                tf = term_freqs[term]
                idf = self.idf_cache.get(term, 0)
                
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / self.avg_doc_length if self.avg_doc_length > 0 else 1))
                score += idf * (numerator / denominator)
            
            if score > 0:
                scores[doc_id] = score
        
        # Normalize scores
        if scores:
            max_score = max(scores.values())
            if max_score > 0:
                scores = {k: v/max_score for k, v in scores.items()}
        
        # Sort và return
        sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        results = []
        for doc_id, score in sorted_docs:
            doc = next((d for d in self.documents if d.get('id') == doc_id), None)
            if doc:
                results.append(SearchResult(
                    id=doc_id,
                    text=doc.get('text', ''),
                    score=score,
                    metadata=doc.get('metadata', {}),
                    source='bm25'
                ))
        
        return results


class CrossEncoderReranker:
    """Reranking dựa trên relevance"""
    
    def rerank(self, query: str, results: List[SearchResult], top_k: int = 5) -> List[SearchResult]:
        """Rerank results"""
        if not results:
            return []
        
        query_lower = query.lower()
        query_tokens = set(query_lower.split())
        
        reranked = []
        for result in results:
            text_lower = result.text.lower()
            
            # Tính relevance score
            relevance = 0
            
            # 1. Exact phrase match
            if query_lower in text_lower:
                relevance += 2.0
            
            # 2. Token overlap
            text_tokens = set(text_lower.split())
            overlap = len(query_tokens & text_tokens)
            relevance += overlap * 0.3
            
            # 3. Position bonus
            first_100 = text_lower[:100]
            if any(token in first_100 for token in query_tokens):
                relevance += 0.5
            
            # 4. Length penalty
            length_penalty = 1.0 / (1 + len(result.text) / 1000)
            
            # Combined score
            final_score = result.score * 0.6 + relevance * 0.4 * length_penalty
            result.score = final_score
            reranked.append(result)
        
        reranked.sort(key=lambda x: x.score, reverse=True)
        return reranked[:top_k]


class ConversationMemory:
    """Smart memory cho conversation"""
    
    def __init__(self, max_turns: int = 5):
        self.history = []
        self.max_turns = max_turns
        self.entities = defaultdict(list)
        
    def add_turn(self, query: str, response: str, entities: List[str] = None):
        """Thêm turn vào memory"""
        self.history.append({
            'query': query,
            'response': response,
            'entities': entities or []
        })
        
        if entities:
            for entity in entities:
                self.entities[entity].append(len(self.history) - 1)
        
        if len(self.history) > self.max_turns:
            old_turn = self.history.pop(0)
            for entity in old_turn['entities']:
                if entity in self.entities:
                    self.entities[entity] = [i-1 for i in self.entities[entity] if i > 0]
    
    def get_context(self, current_query: str) -> str:
        """Lấy context cho query"""
        if not self.history:
            return ""
        
        query_lower = current_query.lower()
        relevant_turns = []
        
        for i, turn in enumerate(self.history):
            has_overlap = any(
                entity.lower() in query_lower 
                for entity in turn['entities']
            )
            
            if has_overlap or i >= len(self.history) - 2:
                relevant_turns.append(turn)
        
        if not relevant_turns:
            return ""
        
        context = "**Ngữ cảnh hội thoại:**\n"
        for turn in relevant_turns[-2:]:
            context += f"- Q: {turn['query']}\n"
            context += f"  A: {turn['response'][:80]}...\n"
        
        return context
    
    def extract_entities(self, text: str) -> List[str]:
        """Extract entities từ text"""
        entity_keywords = [
            'học phí', 'học bổng', 'đăng ký', 'thi', 'điểm',
            'khóa luận', 'thực tập', 'chuyên ngành', 'tín chỉ',
            'cntt', 'tmđt', 'ktpm', 'attt', 'khmt', 'tốt nghiệp',
            'điểm rèn luyện', 'học phần', 'lịch thi'
        ]
        
        entities = []
        text_lower = text.lower()
        
        for keyword in entity_keywords:
            if keyword in text_lower:
                entities.append(keyword)
        
        return entities

class ChatBotAgent:
    """
    Enterprise RAG Agent với:
    - Hybrid Search (Vector + BM25)
    - Cross-encoder Reranking
    - Smart Conversation Memory
    - Giữ nguyên interface cho api.py
    """
    def __init__(self):
        # Core components (giữ nguyên)
        self.embedding_handler = EmbeddingHandler()
        self.vector_store = VectorStore()
        self.llm = get_llm()
        self.keywords = KEYWORDS
        
        # Enterprise components (MỚI)
        self.bm25_searcher = BM25Searcher()
        self.reranker = CrossEncoderReranker()
        self.memory = ConversationMemory(max_turns=5)
        
        # Training program (giữ nguyên)
        self.training_program = {
            "II: Nghệ thuật": {
                "majors": ["Thiết kế đồ họa"],
                "Khóa 17": 372000,
                "Khóa 18-19": 369200,
                "Khóa 20-21": 387000
            },
            "III: Kinh doanh và quản lý, pháp luật": {
                "majors": ["Hệ thống thông tin quản lý", "Quản trị văn phòng", "Thương mại điện tử", "Kinh tế số"],
                "Khóa 17": 387500,
                "Khóa 18-19": 384600,
                "Khóa 20-21": 403200
            },
            "V: Máy tính và công nghệ thông tin, Công nghệ kỹ thuật…": {
                "majors": [
                    "Công nghệ thông tin", "Khoa học máy tính", "Truyền thông và mạng máy tính", "Kỹ thuật phần mềm",
                    "Hệ thống thông tin", "An toàn thông tin", "Công nghệ kỹ thuật điện, điện tử",
                    "Công nghệ ô tô và Giao thông thông minh", "Công nghệ kỹ thuật điều khiển và tự động hóa",
                    "Công nghệ kỹ thuật máy tính", "Công nghệ kỹ thuật điện tử, viễn thông", "Kỹ thuật y sinh",
                    "Kỹ thuật cơ điện tử thông minh và robot"
                ],
                "Khóa 17": 453000,
                "Khóa 18-19": 450000,
                "Khóa 20-21": 467700
            },
            "VII: Báo chí và thông tin…": {
                "majors": ["Truyền thông đa phương tiện", "Công nghệ truyền thông"],
                "Khóa 17": 372000,
                "Khóa 18-19": 369200,
                "Khóa 20-21": 387000
            }
        }
        
        # Cũ (giữ để backward compatible)
        self.chat_history = []
        self.last_topic = None
        
        # Initialize BM25
        self._init_bm25()
        
        print("✅ ChatBotAgent initialized (Enterprise mode)")
        print("   🔍 Hybrid Search: Vector + BM25")
        print("   🎯 Reranking: Enabled")
        print("   🧠 Memory: Smart conversation tracking")
    
    def _init_bm25(self):
        """Initialize BM25 index"""
        try:
            # Lấy documents từ vector store
            documents = self._get_all_documents()
            if documents:
                self.bm25_searcher.index_documents(documents)
            else:
                print("⚠️  No documents for BM25 indexing (will use vector only)")
        except Exception as e:
            print(f"⚠️  BM25 init skipped: {e}")
    
    def _get_all_documents(self) -> List[Dict]:
        """Lấy tất cả documents từ vector store"""
        try:
            # Check if vector_store has get_all_documents method
            if hasattr(self.vector_store, 'get_all_documents'):
                return self.vector_store.get_all_documents()
            
            # Fallback: sample search để lấy documents
            print("⚠️  get_all_documents() not found, using sample search")
            sample_queries = ["học phí", "đăng ký", "thi", "tốt nghiệp", "điều kiện"]
            all_docs = {}
            
            for q in sample_queries:
                emb = self.embedding_handler.generate_embeddings([q])[0]
                results = self.vector_store.search(emb, top_k=100)
                
                for r in results:
                    doc_id = r.id
                    if doc_id not in all_docs:
                        all_docs[doc_id] = {
                            'id': doc_id,
                            'text': r.payload.get('text', ''),
                            'metadata': r.payload.get('metadata', {})
                        }
            
            return list(all_docs.values())
        
        except Exception as e:
            print(f"⚠️  Error getting documents: {e}")
            return []
    
    def run(self, query: str, top_k: int = 50):
        """
        Main method - GIỮ NGUYÊN SIGNATURE để tương thích với api.py
        
        Returns:
            {
                "response": str,
                "search_results": list
            }
        """
        try:
            # 1. XỬ LÝ HỌC PHÍ (structured data)
            if self._is_tuition_fee_query(query):
                return self._handle_tuition_fee(query)
            
            # 2. XỬ LÝ SO SÁNH HỌC PHÍ
            if self._is_comparison_query(query) and "học phí" in query.lower():
                return self._handle_tuition_comparison(query)
            
            # 3. XỬ LÝ GENERAL QUERY với ENTERPRISE PIPELINE
            return self._handle_general_query_enterprise(query, top_k)
        
        except Exception as e:
            print(f"❌ Error in ChatBotAgent.run: {e}")
            import traceback
            traceback.print_exc()
            return {
                "response": "Xin lỗi, tôi gặp lỗi khi xử lý câu hỏi của bạn. Vui lòng thử lại.",
                "search_results": []
            }
    
    def _handle_general_query_enterprise(self, query: str, top_k: int):
        """Xử lý query với enterprise pipeline"""
        try:
            # 1. HYBRID SEARCH
            search_results = self._hybrid_search(query, top_k)
            
            if not search_results:
                return {
                    "response": "Xin lỗi, tôi không tìm thấy thông tin liên quan trong sổ tay ICTU. Bạn có thể diễn đạt lại câu hỏi không?",
                    "search_results": []
                }
            
            # 2. RERANKING
            reranked_results = self.reranker.rerank(query, search_results, top_k=8)
            
            # 3. BUILD CONTEXT
            context = self._build_context_enhanced(reranked_results)
            
            # 4. ADD MEMORY CONTEXT
            memory_context = self.memory.get_context(query)
            
            # 5. GENERATE RESPONSE
            response_text = self._generate_response_with_memory(query, context, memory_context)
            
            # 6. UPDATE MEMORY
            entities = self.memory.extract_entities(query + " " + response_text)
            self.memory.add_turn(query, response_text, entities)
            
            # Update old-style memory (backward compatible)
            self.chat_history.append((query, response_text))
            if len(self.chat_history) > 5:
                self.chat_history.pop(0)
            
            return {
                "response": response_text,
                "search_results": [
                    {
                        "id": r.id,
                        "text": r.text,
                        "score": r.score,
                        "metadata": r.metadata
                    }
                    for r in reranked_results
                ]
            }
        
        except Exception as e:
            print(f"❌ Error in enterprise query handling: {e}")
            import traceback
            traceback.print_exc()
            return {
                "response": "Xin lỗi, tôi gặp lỗi khi tìm kiếm thông tin. Vui lòng thử lại.",
                "search_results": []
            }
    
    def _hybrid_search(self, query: str, top_k: int, alpha: float = 0.7) -> List[SearchResult]:
        """
        Hybrid search: Vector + BM25
        alpha: 0.7 = 70% vector, 30% BM25
        """
        try:
            # 1. Vector search
            query_embedding = self.embedding_handler.generate_embeddings([query])[0]
            vector_results = self.vector_store.search(query_embedding, top_k=top_k)
            
            vector_search_results = []
            for r in vector_results:
                vector_search_results.append(SearchResult(
                    id=r.id,
                    text=r.payload.get("text", ""),
                    score=r.score * alpha,
                    metadata=r.payload.get("metadata", {}),
                    source='vector'
                ))
            
            # 2. BM25 search
            bm25_results = []
            if self.bm25_searcher.indexed:
                try:
                    bm25_raw = self.bm25_searcher.search(query, top_k=top_k)
                    for r in bm25_raw:
                        r.score *= (1 - alpha)
                        r.source = 'bm25'
                        bm25_results.append(r)
                except Exception as e:
                    print(f"⚠️  BM25 search error: {e}")
            
            
            combined = {}
            
            for result in vector_search_results + bm25_results:
                if result.id in combined:
                    combined[result.id].score += result.score
                    combined[result.id].source = 'hybrid'
                else:
                    combined[result.id] = result
            
            
            merged_results = sorted(combined.values(), key=lambda x: x.score, reverse=True)
            
            return merged_results[:top_k]
        
        except Exception as e:
            print(f"❌ Hybrid search error: {e}")
          
            try:
                query_embedding = self.embedding_handler.generate_embeddings([query])[0]
                vector_results = self.vector_store.search(query_embedding, top_k=top_k)
                return [SearchResult(
                    id=r.id,
                    text=r.payload.get("text", ""),
                    score=r.score,
                    metadata=r.payload.get("metadata", {}),
                    source='vector'
                ) for r in vector_results]
            except:
                return []
    
    def _build_context_enhanced(self, results: List[SearchResult]) -> str:
        """Build context với source indicators"""
        context_parts = []
        
        for i, r in enumerate(results[:8], 1):
            text = r.text
            # Clean up
            text = text.replace("Tải về:", "").replace(".xlsm", "")
            text = re.sub(r'\b\d{3}\b', '', text)
            
            # Add source indicator
            source_icon = {
                'vector': '🔍',
                'bm25': '📝',
                'hybrid': '⚡'
            }.get(r.source, '•')
            
            context_parts.append(f"{source_icon} [Nguồn {i}] {text}")
        
        return "\n\n---\n\n".join(context_parts)
    
    def _generate_response_with_memory(self, query: str, context: str, memory_context: str) -> str:
        """Generate response với memory"""
        try:
            system_prompt = """Bạn là trợ lý AI thân thiện hỗ trợ sinh viên ICTU.

**Phong cách trả lời:**
- Tự nhiên, gần gũi như một người bạn tư vấn
- Ngắn gọn, súc tích (3-6 câu)
- Dễ hiểu, tránh thuật ngữ phức tạp
- Có thể dùng emoji tiết chế (✅, ℹ️, 📌)

**Nguyên tắc:**
- CHỈ dựa vào thông tin được cung cấp
- Trích dẫn tự nhiên: "Theo sổ tay sinh viên...", "Dựa trên quy định..."
- Nếu không chắc chắn, nói rõ và gợi ý cách tìm hiểu thêm
- SỬ DỤNG ngữ cảnh hội thoại nếu có
"""
            
            user_prompt = f"""**Câu hỏi:** {query}

"""
            
            if memory_context:
                user_prompt += f"{memory_context}\n\n"
            
            user_prompt += f"""**Thông tin từ sổ tay ICTU:**
{context}

Hãy trả lời câu hỏi một cách tự nhiên và thân thiện. Trả lời bằng tiếng Việt:
"""
            
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            
            response = self.llm.invoke(full_prompt)
            return response.content.strip()
        
        except Exception as e:
            print(f"❌ LLM generation error: {e}")
            sentences = context.split('.')
            return sentences[0].strip() + "." if sentences else "Không tìm thấy thông tin."
    
    
    def _is_tuition_fee_query(self, query: str) -> bool:
        keywords = ["học phí", "bao nhiêu tiền", "mỗi tín chỉ", "đóng tiền"]
        return any(kw in query.lower() for kw in keywords)
    
    def _is_comparison_query(self, query: str) -> bool:
        keywords = ["so sánh", "khác nhau", "giữa", "và", "hơn"]
        return any(kw in query.lower() for kw in keywords)
    
    def _handle_tuition_fee(self, query: str):
        """Xử lý câu hỏi học phí"""
        query_lower = query.lower()
        
        # Xác định khóa
        if "khóa 17" in query_lower:
            course_key = "Khóa 17"
        elif "khóa 20" in query_lower or "khóa 21" in query_lower:
            course_key = "Khóa 20-21"
        else:
            course_key = "Khóa 18-19"
        
        # Tìm ngành với match dài nhất (chính xác nhất)
        major = None
        best_match_length = 0
        
        for block in self.training_program.values():
            for m in block["majors"]:
                m_lower = m.lower()
                if m_lower in query_lower:
                    if len(m_lower) > best_match_length:
                        major = m
                        best_match_length = len(m_lower)
        
        # Kiểm tra từ viết tắt nếu không tìm thấy
        if not major:
            abbreviations = {
                "cntt": "Công nghệ thông tin",
                "khmt": "Khoa học máy tính",
                "ktpm": "Kỹ thuật phần mềm",
                "attt": "An toàn thông tin",
                "httt": "Hệ thống thông tin",
                "tmđt": "Thương mại điện tử",
                "tmdt": "Thương mại điện tử",
            }
            for abbr, full_name in abbreviations.items():
                if abbr in query_lower:
                    major = full_name
                    break
        
        if not major:
            return {
                "response": "Bạn muốn hỏi về học phí của ngành nào? Hãy cho tôi biết tên ngành học nhé! 😊",
                "search_results": []
            }
        
        # Lấy học phí
        fee = None
        for block in self.training_program.values():
            if major in block["majors"]:
                fee = block.get(course_key)
                break
        
        if not fee:
            return {
                "response": f"Xin lỗi, tôi không tìm thấy thông tin học phí cho ngành {major}.",
                "search_results": []
            }
        
        # ✅ FIX: Lấy thêm search results từ database
        additional_results = []
        try:
            search_results = self._hybrid_search(query, top_k=8)
            if search_results:
                reranked_results = self.reranker.rerank(query, search_results, top_k=7)
                additional_results = [
                    {
                        "id": r.id,
                        "text": r.text,
                        "score": r.score * 0.8,
                        "metadata": r.metadata
                    }
                    for r in reranked_results
                ]
        except Exception as e:
            print(f"⚠️ Could not fetch additional results: {e}")
        
        # Build response
        response = f"Học phí ngành {major} {course_key} là **{fee:,} đồng/tín chỉ**."
        
        if "20" in course_key:
            response += "\n\nℹ️ Đây là mức học phí hiện hành cho sinh viên đang theo học."
        
        # ✅ FIX: Sử dụng ID format chuẩn thay vì "structured_data"
        import uuid
        structured_id = f"tuition_{uuid.uuid4().hex[:8]}"  # Tạo ID dạng tuition_abc12345
        
        return {
            "response": response,
            "search_results": [
                {
                    "id": structured_id,  # ✅ Đổi từ "structured_data" sang format chuẩn
                    "text": f"Học phí {major} {course_key}: {fee:,} đồng/tín chỉ",
                    "score": 1.0,
                    "metadata": {"source": "training_program"}
                }
            ] + additional_results
        }
    
    def _handle_tuition_comparison(self, query: str):
        """Xử lý so sánh học phí"""
        query_lower = query.lower()
        
        # Tìm 2 ngành
        majors_found = []
        for block in self.training_program.values():
            for major in block["majors"]:
                if major.lower() in query_lower:
                    majors_found.append(major)
        
        if len(majors_found) < 2:
            return self._handle_general_query_enterprise(query, 50)
        
        major1, major2 = majors_found[0], majors_found[1]
        
        # Xác định khóa
        if "khóa 17" in query_lower:
            course_key = "Khóa 17"
        elif "khóa 20" in query_lower or "khóa 21" in query_lower:
            course_key = "Khóa 20-21"
        else:
            course_key = "Khóa 18-19"
        
        # Lấy học phí
        fees = {}
        for major in [major1, major2]:
            for block in self.training_program.values():
                if major in block["majors"]:
                    fees[major] = block.get(course_key)
                    break
        
        if len(fees) < 2:
            return self._handle_general_query_enterprise(query, 50)
        
        fee1, fee2 = fees[major1], fees[major2]
        diff = fee1 - fee2
        
        response = f"""So sánh học phí {course_key}:

📌 **{major1}**: {fee1:,} đồng/tín chỉ
📌 **{major2}**: {fee2:,} đồng/tín chỉ

"""
        
        if diff > 0:
            response += f"➡️ Học phí ngành {major1} cao hơn {abs(diff):,} đồng/tín chỉ."
        elif diff < 0:
            response += f"➡️ Học phí ngành {major2} cao hơn {abs(diff):,} đồng/tín chỉ."
        else:
            response += "➡️ Hai ngành có học phí bằng nhau."
        
        return {
            "response": response,
            "search_results": [{
                "id": "comparison",
                "text": response,
                "score": 1.0,
                "metadata": {"source": "training_program"}
            }]
        }



if __name__ == "__main__":
    print("🚀 Testing Enterprise ChatBotAgent...")
    print("="*70)
    
    try:
        
        bot = ChatBotAgent()
        
        print("\n" + "="*70)
        print("📝 TEST SUITE")
        print("="*70)
        
        
        test_cases = [
            {
                "name": "Structured Data - Học phí",
                "query": "Học phí ngành Công nghệ thông tin khóa 20 là bao nhiêu?",
                "expected": ["467700", "đồng", "tín chỉ"]
            },
            {
                "name": "Comparison - So sánh học phí",
                "query": "So sánh học phí CNTT và TMĐT khóa 20-21",
                "expected": ["so sánh", "cao hơn"]
            },
            {
                "name": "General Query - Đăng ký học phần",
                "query": "Làm thế nào để đăng ký học phần?",
                "expected": ["đăng ký", "học phần"]
            },
            {
                "name": "Natural Language - Casual",
                "query": "tui muốn biết mấy tiền 1 tín cntt",
                "expected": ["467700", "công nghệ"]
            },
            {
                "name": "Regulation - Điều kiện tốt nghiệp",
                "query": "Điều kiện tốt nghiệp là gì?",
                "expected": ["điều kiện", "tốt nghiệp"]
            },
            {
                "name": "Follow-up Question",
                "query": "Còn điểm rèn luyện thì sao?",
                "expected": ["điểm", "rèn luyện"]
            }
        ]
        
        
        results = []
        for i, test in enumerate(test_cases, 1):
            print(f"\n{'─'*70}")
            print(f"[{i}/{len(test_cases)}] {test['name']}")
            print(f"{'─'*70}")
            print(f"❓ Query: {test['query']}")
            
            import time
            start = time.time()
            result = bot.run(test['query'], top_k=50)
            elapsed = time.time() - start
            
            print(f"\n💬 Response:")
            print(f"   {result['response']}")
            
            print(f"\n📊 Metadata:")
            print(f"   ⏱️  Time: {elapsed:.3f}s")
            print(f"   📚 Sources: {len(result['search_results'])}")
            
            if result['search_results']:
                print(f"   🎯 Top score: {result['search_results'][0]['score']:.3f}")
                if 'source' in result['search_results'][0].get('metadata', {}):
                    print(f"   🔍 Search type: {result['search_results'][0]['metadata']['source']}")
            
            
            response_lower = result['response'].lower()
            matched = sum(1 for kw in test['expected'] if kw in response_lower)
            accuracy = matched / len(test['expected']) * 100
            
            print(f"   ✅ Accuracy: {accuracy:.0f}% ({matched}/{len(test['expected'])} keywords)")
            
            results.append({
                "test": test['name'],
                "query": test['query'],
                "time": elapsed,
                "accuracy": accuracy,
                "num_sources": len(result['search_results'])
            })
        
    
        print(f"\n{'='*70}")
        print("📈 SUMMARY")
        print(f"{'='*70}")
        
        avg_time = sum(r['time'] for r in results) / len(results)
        avg_accuracy = sum(r['accuracy'] for r in results) / len(results)
        avg_sources = sum(r['num_sources'] for r in results) / len(results)
        
        print(f"\n✅ Tests completed: {len(results)}")
        print(f"⏱️  Avg response time: {avg_time:.3f}s")
        print(f"🎯 Avg accuracy: {avg_accuracy:.1f}%")
        print(f"📚 Avg sources: {avg_sources:.1f}")
        
        print(f"\n{'─'*70}")
        print("Per-test results:")
        print(f"{'─'*70}")
        for r in results:
            print(f"  {r['test'][:30]:30s} | Acc: {r['accuracy']:3.0f}% | Time: {r['time']:.3f}s | Sources: {r['num_sources']}")
        
        # Test conversation memory
        print(f"\n{'='*70}")
        print("🧠 MEMORY TEST - Follow-up Conversation")
        print(f"{'='*70}")
        
        print("\n[Turn 1]")
        print("Q: Học phí CNTT khóa 20 là bao nhiêu?")
        result1 = bot.run("Học phí CNTT khóa 20 là bao nhiêu?")
        print(f"A: {result1['response']}")
        
        print("\n[Turn 2 - Follow-up]")
        print("Q: Còn điều kiện đầu vào của nó thế nào?")
        result2 = bot.run("Còn điều kiện đầu vào của nó thế nào?")
        print(f"A: {result2['response']}")
        
        print(f"\n📝 Memory context used: {bool(bot.memory.get_context('điều kiện đầu vào'))}")
        print(f"🏷️  Entities tracked: {list(bot.memory.entities.keys())}")
        
        # Component status
        print(f"\n{'='*70}")
        print("🔧 COMPONENT STATUS")
        print(f"{'='*70}")
        
        print(f"  🔍 Vector Search: ✅ Active")
        print(f"  📝 BM25 Search: {'✅ Active' if bot.bm25_searcher.indexed else '⚠️  Not indexed'}")
        print(f"  🎯 Reranking: ✅ Active")
        print(f"  🧠 Memory: ✅ Active ({len(bot.memory.history)} turns)")
        
        if bot.bm25_searcher.indexed:
            print(f"  📊 BM25 Documents: {len(bot.bm25_searcher.documents)}")
            print(f"  📖 BM25 Vocab size: {len(bot.bm25_searcher.idf_cache)}")
        
        print(f"\n{'='*70}")
        print("✨ TESTING COMPLETED!")
        print(f"{'='*70}")
        
        print("\n💡 Tips:")
        print("  1. If BM25 not indexed, add get_all_documents() to vector_store.py")
        print("  2. Tune alpha in _hybrid_search() for better results")
        print("  3. Monitor response quality and adjust reranking weights")
        print("  4. Check memory context for follow-up question handling")
        
    except Exception as e:
        print(f"\n❌ Test error: {e}")
        import traceback
        traceback.print_exc()
        
        print("\n🔍 Troubleshooting:")
        print("  - Check if Qdrant is running")
        print("  - Verify vector_store has indexed documents")
        print("  - Check LLM configuration in llm_config.py")
        print("  - Ensure embeddings model is loaded")