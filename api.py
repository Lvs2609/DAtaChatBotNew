from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agents import ChatBotAgent
import bcrypt
import jwt
import asyncpg
from datetime import datetime, timedelta
from typing import Optional
import logging
import json
import os
import asyncio
import time


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ChatBot ICTU API",
    description="API for ICTU Student ChatBot",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000", 
        "http://127.0.0.1:3000",
        "http://localhost:3001"  
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "PUT", "PATCH", "OPTIONS"], 
    allow_headers=["*"],
)

# Cấu hình database và JWT - Performance tuned
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:123456@localhost:5432/chatbot_db")
SECRET_KEY = "simple-secret-key-for-development"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 1440


db_pool = None

async def init_db():
    """Initialize database connection pool with optimized settings"""
    global db_pool
    try:
        db_pool = await asyncpg.create_pool(
            dsn=DATABASE_URL,
            min_size=2,      
            max_size=10,    
            timeout=15,      
            command_timeout=30,
            max_queries=50000,
            max_inactive_connection_lifetime=300,  
            # Tối ưu performance
            server_settings={
                'application_name': 'chatbot_ictu',
                'tcp_keepalives_idle': '600',
                'tcp_keepalives_interval': '30',
                'tcp_keepalives_count': '3',
            }
        )
        
        # Test connection
        async with db_pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
            
        logger.info(f"Database pool created successfully with {db_pool._minsize}-{db_pool._maxsize} connections")
        return True
        
    except Exception as e:
        logger.error(f"Failed to create database pool: {e}")
        return False

async def get_db_connection():
    """Get database connection with timeout handling"""
    if db_pool is None:
        success = await init_db()
        if not success:
            raise HTTPException(status_code=503, detail="Database service unavailable")
    
    try:
        # Sử dụng timeout ngắn hơn để acquire connection
        connection = await asyncio.wait_for(db_pool.acquire(), timeout=5.0)
        return connection
    except asyncio.TimeoutError:
        logger.error("Database connection timeout")
        raise HTTPException(status_code=503, detail="Database connection timeout")
    except Exception as e:
        logger.error(f"Database connection error: {e}")
        raise HTTPException(status_code=503, detail="Database connection failed")

def release_db_connection(connection):
    """Release database connection safely"""
    if connection and db_pool:
        try:
            # Release without blocking
            asyncio.create_task(db_pool.release(connection))
        except Exception as e:
            logger.error(f"Error releasing connection: {e}")


bot = None
try:
    bot = ChatBotAgent()
    logger.info("ChatBot agent initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize ChatBot agent: {e}")

# Models - Validation tối ưu
class UserLogin(BaseModel):
    username: str
    password: str
    
    class Config:
        str_strip_whitespace = True  # Auto strip whitespace

class UserRegister(BaseModel):
    username: str
    password: str
    email: str
    
    class Config:
        str_strip_whitespace = True

class QueryRequest(BaseModel):
    query: str
    top_k: int = 50

class ThreadRequest(BaseModel):
    user_id: int
    thread_id: str
    title: str
    username: str  # Thêm trường username bắt buộc

class ThreadUpdateRequest(BaseModel):
    title: str
    
    class Config:
        str_strip_whitespace = True

class MessageRequest(BaseModel):
    thread_id: str
    sender: str
    text: str
    search_results: Optional[list] = None
    username: Optional[str] = None  # Thêm username cho messages
    user_id: Optional[int] = None   # Thêm user_id cho messages

# JWT functions - Cached for performance
def create_access_token(data: dict):
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def verify_token(authorization: str = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Token not provided")
    
    token = authorization.split(" ")[1]
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")
        if user_id is None:
            raise HTTPException(status_code=401, detail="Invalid token")
        return int(user_id)
    except jwt.PyJWTError as e:
        logger.error(f"JWT decode error: {e}")
        raise HTTPException(status_code=401, detail="Invalid token")

# Startup event
@app.on_event("startup")
async def startup_event():
    start_time = time.time()
    success = await init_db()
    init_time = time.time() - start_time
    
    logger.info(f"Application startup completed in {init_time:.2f}s")
    logger.info(f"Database status: {'connected' if success else 'disconnected'}")
    logger.info(f"ChatBot status: {'ready' if bot else 'unavailable'}")

# Health check với chi tiết performance
@app.get("/health")
async def health_check():
    start_time = time.time()
    
    # Test database
    db_status = "disconnected"
    db_latency = None
    if db_pool:
        try:
            db_start = time.time()
            async with db_pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            db_latency = round((time.time() - db_start) * 1000, 2)  # ms
            db_status = "connected"
        except Exception as e:
            db_status = f"error: {str(e)[:50]}"
    
    response_time = round((time.time() - start_time) * 1000, 2)
    
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "database": {
            "status": db_status,
            "latency_ms": db_latency,
            "pool_size": f"{len(db_pool._holders)}/{db_pool._maxsize}" if db_pool else "N/A"
        },
        "chatbot": "ready" if bot else "unavailable",
        "response_time_ms": response_time,
        "version": "1.0.0"
    }

# Đăng ký - Performance optimized
@app.post("/register")
async def register_user(user: UserRegister):
    start_time = time.time()
    connection = None
    
    try:
        # Fast validation
        if len(user.username) < 3:
            raise HTTPException(status_code=400, detail="Tên đăng nhập phải có ít nhất 3 ký tự")
        
        if len(user.password) < 3:
            raise HTTPException(status_code=400, detail="Mật khẩu phải có ít nhất 3 ký tự")
        
        if "@" not in user.email or "." not in user.email:
            raise HTTPException(status_code=400, detail="Email không hợp lệ")
        
        connection = await get_db_connection()
        
        # Check existing user efficiently
        existing_user = await connection.fetchval(
            "SELECT EXISTS(SELECT 1 FROM users WHERE username = $1 OR email = $2)", 
            user.username, user.email
        )
        
        if existing_user:
            raise HTTPException(status_code=400, detail="Tên đăng nhập hoặc email đã tồn tại")
        
        # Hash password with faster rounds
        hashed_password = bcrypt.hashpw(user.password.encode('utf-8'), bcrypt.gensalt(rounds=8))
        
        # Insert with single query
        user_id = await connection.fetchval("""
            INSERT INTO users (username, password_hash, email, plain_password, role, created_at)
            VALUES ($1, $2, $3, $4, 'student', $5) RETURNING id
        """, user.username, hashed_password.decode('utf-8'), user.email, user.password, datetime.utcnow())
        
        process_time = round((time.time() - start_time) * 1000, 2)
        logger.info(f"User registered: {user.username} (ID: {user_id}) in {process_time}ms")
        
        return {
            "message": "Đăng ký thành công", 
            "user_id": user_id,
            "_meta": {"process_time_ms": process_time}
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Registration error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi server khi đăng ký")
    finally:
        if connection:
            release_db_connection(connection)

# Đăng nhập - Performance optimized
@app.post("/login")
async def login_user(user: UserLogin):
    start_time = time.time()
    connection = None
    
    try:
        # Fast validation
        if not user.username or not user.password:
            raise HTTPException(status_code=400, detail="Vui lòng nhập đầy đủ thông tin")
        
        connection = await get_db_connection()
        
        # Single query optimization
        db_start = time.time()
        result = await connection.fetchrow(
            "SELECT id, password_hash, username FROM users WHERE username = $1", 
            user.username
        )
        db_time = round((time.time() - db_start) * 1000, 2)
        
        if not result:
            
            bcrypt.checkpw(b"fake", b"$2b$08$fake.hash.to.prevent.timing.attacks")
            raise HTTPException(status_code=401, detail="Tên đăng nhập hoặc mật khẩu không đúng")
        
        # Password verification
        password_start = time.time()
        if not bcrypt.checkpw(user.password.encode('utf-8'), result['password_hash'].encode('utf-8')):
            raise HTTPException(status_code=401, detail="Tên đăng nhập hoặc mật khẩu không đúng")
        password_time = round((time.time() - password_start) * 1000, 2)
        
        # Create token
        token_start = time.time()
        token = create_access_token({"sub": str(result['id'])})
        token_time = round((time.time() - token_start) * 1000, 2)
        
        total_time = round((time.time() - start_time) * 1000, 2)
        
        logger.info(f"Login successful: {user.username} (ID: {result['id']}) in {total_time}ms "
                   f"(db: {db_time}ms, pwd: {password_time}ms, token: {token_time}ms)")
        
        return {
            "access_token": token, 
            "token_type": "bearer", 
            "user_id": result['id'],
            "username": result['username'],
            "_meta": {
                "process_time_ms": total_time,
                "performance": {
                    "database_query_ms": db_time,
                    "password_check_ms": password_time,
                    "token_creation_ms": token_time
                }
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Login error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi server khi đăng nhập")
    finally:
        if connection:
            release_db_connection(connection)


@app.post("/threads")
async def save_thread(thread: ThreadRequest, current_user: int = Depends(verify_token)):
    connection = None
    try:
        if thread.user_id != current_user:
            raise HTTPException(status_code=403, detail="Không có quyền")
        
        connection = await get_db_connection()
        current_time = datetime.utcnow()
        
        # Insert/Update với username
        await connection.execute("""
            INSERT INTO threads (id, user_id, title, username, created_at, updated_at)
            VALUES ($1, $2, $3, $4, $5, $5)
            ON CONFLICT (id) DO UPDATE SET 
                title = EXCLUDED.title, 
                username = EXCLUDED.username,
                updated_at = $5
        """, thread.thread_id, thread.user_id, thread.title, thread.username, current_time)
        
        logger.info(f"Thread saved: {thread.thread_id} for user {thread.username} with title: {thread.title}")
        
        return {"message": "Success", "thread_id": thread.thread_id, "title": thread.title}
        
    except Exception as e:
        logger.error(f"Save thread error: {e}")
        raise HTTPException(status_code=500, detail=f"Lỗi lưu thread: {str(e)}")
    finally:
        if connection:
            release_db_connection(connection)

@app.put("/threads/{thread_id}/title")
async def update_thread_title(thread_id: str, update_data: ThreadUpdateRequest, current_user: int = Depends(verify_token)):
    """Cập nhật title của thread"""
    connection = None
    try:
        if not update_data.title.strip():
            raise HTTPException(status_code=400, detail="Title không được để trống")
        
        connection = await get_db_connection()
        
        # Kiểm tra quyền sở hữu thread
        thread_owner = await connection.fetchval(
            "SELECT user_id FROM threads WHERE id = $1", thread_id
        )
        
        if not thread_owner:
            raise HTTPException(status_code=404, detail="Thread không tồn tại")
        
        if thread_owner != current_user:
            raise HTTPException(status_code=403, detail="Không có quyền chỉnh sửa thread này")
        
       
        updated_rows = await connection.execute("""
            UPDATE threads 
            SET title = $1, updated_at = $2
            WHERE id = $3 AND user_id = $4
        """, update_data.title.strip(), datetime.utcnow(), thread_id, current_user)
        
        if updated_rows == "UPDATE 0":
            raise HTTPException(status_code=404, detail="Không thể cập nhật thread")
        
        logger.info(f"Thread title updated: {thread_id} -> '{update_data.title}' by user {current_user}")
        
        return {
            "message": "Cập nhật title thành công", 
            "thread_id": thread_id, 
            "new_title": update_data.title
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Update thread title error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi cập nhật title thread")
    finally:
        if connection:
            release_db_connection(connection)

@app.get("/threads/{user_id}")
async def get_threads(user_id: int, current_user: int = Depends(verify_token)):
    connection = None
    try:
        if user_id != current_user:
            raise HTTPException(status_code=403, detail="Không có quyền")
        
        connection = await get_db_connection()
        
        threads = await connection.fetch("""
            SELECT id, title, username, created_at, updated_at
            FROM threads 
            WHERE user_id = $1 AND (is_deleted IS NULL OR is_deleted = FALSE)
            ORDER BY COALESCE(updated_at, created_at) DESC
            LIMIT 100
        """, user_id)
        
        return [
            {
                "id": row['id'], 
                "title": row['title'],
                "username": row['username'],
                "created_at": row['created_at'].isoformat() if row['created_at'] else None,
                "updated_at": row['updated_at'].isoformat() if row['updated_at'] else None
            }
            for row in threads
        ]
        
    except Exception as e:
        logger.error(f"Get threads error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi lấy threads")
    finally:
        if connection:
            release_db_connection(connection)

@app.delete("/threads/{thread_id}")
async def delete_thread(thread_id: str, current_user: int = Depends(verify_token)):
    connection = None
    try:
        connection = await get_db_connection()
        
        # Kiểm tra quyền và đếm threads chưa bị xóa
        result = await connection.fetchrow("""
            SELECT 
                t.user_id,
                (SELECT COUNT(*) FROM threads WHERE user_id = t.user_id AND (is_deleted IS NULL OR is_deleted = FALSE)) as active_thread_count
            FROM threads t 
            WHERE t.id = $1 AND (t.is_deleted IS NULL OR t.is_deleted = FALSE)
        """, thread_id)
        
        if not result:
            raise HTTPException(status_code=404, detail="Thread không tồn tại hoặc đã bị xóa")
        
        if result['user_id'] != current_user:
            raise HTTPException(status_code=403, detail="Không có quyền")
        
        if result['active_thread_count'] <= 1:
            raise HTTPException(status_code=400, detail="Không thể xóa thread cuối cùng")
        
       
        async with connection.transaction():
            await connection.execute("""
                UPDATE messages SET is_deleted = TRUE, updated_at = $1 
                WHERE thread_id = $2
            """, datetime.utcnow(), thread_id)
            
            await connection.execute("""
                UPDATE threads SET is_deleted = TRUE, updated_at = $1 
                WHERE id = $2
            """, datetime.utcnow(), thread_id)
        
        logger.info(f"Thread soft deleted: {thread_id} by user {current_user}")
        
        return {"message": "Xóa thành công"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete thread error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi xóa thread")
    finally:
        if connection:
            release_db_connection(connection)


@app.post("/messages")
async def save_message(message: MessageRequest, current_user: int = Depends(verify_token)):
    connection = None
    try:
        connection = await get_db_connection()
        
        
        thread_info = await connection.fetchrow(
            "SELECT user_id, username FROM threads WHERE id = $1", message.thread_id
        )
        
        if not thread_info:
            raise HTTPException(status_code=404, detail="Thread không tồn tại")
        
        if thread_info['user_id'] != current_user:
            raise HTTPException(status_code=403, detail="Không có quyền")
        
        search_results_json = json.dumps(message.search_results) if message.search_results else None
        
        
        await connection.execute("""
            INSERT INTO messages (thread_id, sender, text, search_results, username, user_id, timestamp)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
        """, message.thread_id, message.sender, message.text, search_results_json, 
            thread_info['username'], current_user, datetime.utcnow())
        
        return {"message": "Success"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Save message error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi lưu tin nhắn")
    finally:
        if connection:
            release_db_connection(connection)

@app.get("/messages/{thread_id}")
async def get_messages(thread_id: str, current_user: int = Depends(verify_token)):
    connection = None
    try:
        connection = await get_db_connection()
        
        
        thread_user = await connection.fetchval(
            "SELECT user_id FROM threads WHERE id = $1 AND (is_deleted IS NULL OR is_deleted = FALSE)", 
            thread_id
        )
        
        if not thread_user:
            raise HTTPException(status_code=404, detail="Thread không tồn tại hoặc đã bị xóa")
        
        if thread_user != current_user:
            raise HTTPException(status_code=403, detail="Không có quyền")
        
        
        messages = await connection.fetch("""
            SELECT sender, text, search_results, username, timestamp
            FROM messages 
            WHERE thread_id = $1 AND (is_deleted IS NULL OR is_deleted = FALSE)
            ORDER BY timestamp ASC
            LIMIT 1000
        """, thread_id)
        
        result = []
        for row in messages:
            search_results = []
            if row['search_results']:
                try:
                    search_results = json.loads(row['search_results'])
                except:
                    pass
            
            result.append({
                "sender": row['sender'],
                "text": row['text'],
                "search_results": search_results,
                "username": row['username'],
                "timestamp": row['timestamp'].isoformat() if row['timestamp'] else None
            })
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get messages error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi lấy tin nhắn")
    finally:
        if connection:
            release_db_connection(connection)

@app.post("/chat")
async def chat_with_bot(request: QueryRequest):
    try:
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query không được để trống")
        
        if not bot:
            raise HTTPException(status_code=503, detail="ChatBot service không khả dụng")
        
        start_time = time.time()
        result = bot.run(query=request.query, top_k=request.top_k)
        process_time = round((time.time() - start_time) * 1000, 2)
        
        logger.info(f"Chat processed in {process_time}ms")
        
        return {
            "response": result.get("response", "Không có phản hồi"),
            "search_results": result.get("search_results", []),
            "_meta": {"process_time_ms": process_time}
        }
        
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi xử lý chat")


@app.get("/admin/users")
async def get_all_users(current_user: int = Depends(verify_token)):
    """Lấy danh sách tài khoản sinh viên - chỉ admin"""
    connection = None
    try:
        connection = await get_db_connection()
        
       
        admin_check = await connection.fetchval(
            "SELECT role FROM users WHERE id = $1", current_user
        )
        
        if admin_check != 'admin':
            raise HTTPException(status_code=403, detail="Chỉ admin mới có quyền truy cập")
        
        
        users = await connection.fetch("""
            SELECT 
                id, username, email, role, created_at, plain_password,
                (SELECT COUNT(*) FROM threads WHERE user_id = users.id) as thread_count,
                (SELECT COUNT(*) FROM messages WHERE user_id = users.id) as message_count
            FROM users 
            WHERE role = 'student'
            ORDER BY created_at DESC
            LIMIT 1000
        """)
        
        result = []
        for user in users:
            result.append({
                "id": user['id'],
                "username": user['username'],
                "email": user['email'],
                "role": user['role'],
                "password": user['plain_password'] or "***",  # Hiển thị mật khẩu gốc
                "created_at": user['created_at'].isoformat() if user['created_at'] else None,
                "thread_count": user['thread_count'],
                "message_count": user['message_count']
            })
        
        return {"users": result, "total": len(result)}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get users error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi lấy danh sách người dùng")
    finally:
        if connection:
            release_db_connection(connection)

@app.post("/admin/users")
async def create_user(user: UserRegister, current_user: int = Depends(verify_token)):
    """Tạo tài khoản sinh viên mới - chỉ admin"""
    connection = None
    try:
        connection = await get_db_connection()
        
        # Kiểm tra quyền admin
        admin_check = await connection.fetchval(
            "SELECT role FROM users WHERE id = $1", current_user
        )
        
        if admin_check != 'admin':
            raise HTTPException(status_code=403, detail="Chỉ admin mới có quyền tạo tài khoản")
        
        
        if len(user.username) < 3:
            raise HTTPException(status_code=400, detail="Tên đăng nhập phải có ít nhất 3 ký tự")
        
        if len(user.password) < 3:
            raise HTTPException(status_code=400, detail="Mật khẩu phải có ít nhất 3 ký tự")
        
        if "@" not in user.email or "." not in user.email:
            raise HTTPException(status_code=400, detail="Email không hợp lệ")
        
        
        existing_user = await connection.fetchval(
            "SELECT EXISTS(SELECT 1 FROM users WHERE username = $1 OR email = $2)", 
            user.username, user.email
        )
        
        if existing_user:
            raise HTTPException(status_code=400, detail="Tên đăng nhập hoặc email đã tồn tại")
        
       
        hashed_password = bcrypt.hashpw(user.password.encode('utf-8'), bcrypt.gensalt(rounds=8))
        
        
        user_id = await connection.fetchval("""
            INSERT INTO users (username, password_hash, email, plain_password, role, created_at)
            VALUES ($1, $2, $3, $4, 'student', $5) RETURNING id
        """, user.username, hashed_password.decode('utf-8'), user.email, user.password, datetime.utcnow())
        
        logger.info(f"Admin {current_user} created student: {user.username} (ID: {user_id})")
        
        return {
            "message": "Tạo tài khoản sinh viên thành công", 
            "user_id": user_id,
            "username": user.username
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Create user error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi tạo tài khoản")
    finally:
        if connection:
            release_db_connection(connection)

class UserUpdateRequest(BaseModel):
    username: Optional[str] = None
    email: Optional[str] = None
    password: Optional[str] = None
    role: Optional[str] = None
    
    class Config:
        str_strip_whitespace = True

@app.put("/admin/users/{user_id}")
async def update_user(user_id: int, update_data: UserUpdateRequest, current_user: int = Depends(verify_token)):
    """Cập nhật tài khoản sinh viên - chỉ admin"""
    connection = None
    try:
        connection = await get_db_connection()
        
        
        admin_check = await connection.fetchval(
            "SELECT role FROM users WHERE id = $1", current_user
        )
        
        if admin_check != 'admin':
            raise HTTPException(status_code=403, detail="Chỉ admin mới có quyền sửa tài khoản")
        
        
        existing_user = await connection.fetchrow(
            "SELECT username, email, role FROM users WHERE id = $1", user_id
        )
        
        if not existing_user:
            raise HTTPException(status_code=404, detail="Người dùng không tồn tại")
        
        if existing_user['role'] == 'admin':
            raise HTTPException(status_code=403, detail="Không thể sửa tài khoản admin")
        
       
        update_fields = []
        update_values = []
        param_count = 1
        
        if update_data.username and update_data.username != existing_user['username']:
            if len(update_data.username) < 3:
                raise HTTPException(status_code=400, detail="Tên đăng nhập phải có ít nhất 3 ký tự")
            
           
            username_exists = await connection.fetchval(
                "SELECT EXISTS(SELECT 1 FROM users WHERE username = $1 AND id != $2)", 
                update_data.username, user_id
            )
            if username_exists:
                raise HTTPException(status_code=400, detail="Tên đăng nhập đã tồn tại")
            
            update_fields.append(f"username = ${param_count}")
            update_values.append(update_data.username)
            param_count += 1
        
        if update_data.email and update_data.email != existing_user['email']:
            if "@" not in update_data.email or "." not in update_data.email:
                raise HTTPException(status_code=400, detail="Email không hợp lệ")
            
           
            email_exists = await connection.fetchval(
                "SELECT EXISTS(SELECT 1 FROM users WHERE email = $1 AND id != $2)", 
                update_data.email, user_id
            )
            if email_exists:
                raise HTTPException(status_code=400, detail="Email đã tồn tại")
            
            update_fields.append(f"email = ${param_count}")
            update_values.append(update_data.email)
            param_count += 1
        
        if update_data.password:
            if len(update_data.password) < 3:
                raise HTTPException(status_code=400, detail="Mật khẩu phải có ít nhất 3 ký tự")
            
            hashed_password = bcrypt.hashpw(update_data.password.encode('utf-8'), bcrypt.gensalt(rounds=8))
            update_fields.append(f"password_hash = ${param_count}")
            update_values.append(hashed_password.decode('utf-8'))
            param_count += 1

            update_fields.append(f"plain_password = ${param_count}")
            update_values.append(update_data.password)  
            param_count += 1
        
        
        
        if not update_fields:
            return {"message": "Không có thay đổi nào", "user_id": user_id}
        
       
        query = f"UPDATE users SET {', '.join(update_fields)} WHERE id = ${param_count}"
        update_values.append(user_id)
        
        await connection.execute(query, *update_values)
        
        logger.info(f"Admin {current_user} updated student {user_id}: {update_fields}")
        
        return {
            "message": "Cập nhật tài khoản sinh viên thành công", 
            "user_id": user_id,
            "updated_fields": update_fields
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Update user error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi cập nhật tài khoản")
    finally:
        if connection:
            release_db_connection(connection)

@app.delete("/admin/users/{user_id}")
async def delete_user(user_id: int, current_user: int = Depends(verify_token)):
    """Xóa tài khoản sinh viên - chỉ admin"""
    connection = None
    try:
        connection = await get_db_connection()
        
      
        admin_check = await connection.fetchval(
            "SELECT role FROM users WHERE id = $1", current_user
        )
        
        if admin_check != 'admin':
            raise HTTPException(status_code=403, detail="Chỉ admin mới có quyền xóa tài khoản")
        
      
        user_info = await connection.fetchrow(
            "SELECT username, role FROM users WHERE id = $1", user_id
        )
        
        if not user_info:
            raise HTTPException(status_code=404, detail="Người dùng không tồn tại")
        
        if user_info['role'] == 'admin':
            raise HTTPException(status_code=403, detail="Không thể xóa tài khoản admin")
        
        # Xóa trong transaction
        async with connection.transaction():
            # Xóa messages
            await connection.execute("DELETE FROM messages WHERE user_id = $1", user_id)
            # Xóa threads
            await connection.execute("DELETE FROM threads WHERE user_id = $1", user_id)
            # Xóa user
            await connection.execute("DELETE FROM users WHERE id = $1", user_id)
        
        logger.info(f"Admin {current_user} deleted student {user_id} ({user_info['username']})")
        
        return {
            "message": f"Đã xóa tài khoản sinh viên '{user_info['username']}' và tất cả dữ liệu liên quan",
            "deleted_user": user_info['username']
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete user error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi xóa tài khoản")
    finally:
        if connection:
            release_db_connection(connection)

@app.get("/admin/stats")
async def get_admin_stats(current_user: int = Depends(verify_token)):
    """Lấy thống kê hệ thống - chỉ admin"""
    connection = None
    try:
        connection = await get_db_connection()
        
       
        admin_check = await connection.fetchval(
            "SELECT role FROM users WHERE id = $1", current_user
        )
        
        if admin_check != 'admin':
            raise HTTPException(status_code=403, detail="Chỉ admin mới có quyền truy cập")
        
       
        stats = await connection.fetchrow("""
            SELECT 
                (SELECT COUNT(*) FROM users) as total_users,
                (SELECT COUNT(*) FROM users WHERE role = 'admin') as admin_count,
                (SELECT COUNT(*) FROM users WHERE role = 'student') as student_count,
                (SELECT COUNT(*) FROM threads) as total_threads,
                (SELECT COUNT(*) FROM messages) as total_messages,
                (SELECT COUNT(*) FROM users WHERE created_at > NOW() - INTERVAL '7 days') as new_users_week,
                (SELECT COUNT(*) FROM threads WHERE created_at > NOW() - INTERVAL '7 days') as new_threads_week
        """)
        
        return {
            "users": {
                "total_users": stats['total_users'],
                "admin_count": stats['admin_count'], 
                "student_count": stats['student_count'],
                "new_users_this_week": stats['new_users_week']
            },
            "threads": {
                "total_threads": stats['total_threads'],
                "new_threads_this_week": stats['new_threads_week']
            },
            "messages": {
                "total_messages": stats['total_messages']
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Get admin stats error: {e}")
        raise HTTPException(status_code=500, detail="Lỗi lấy thống kê")
    finally:
        if connection:
            release_db_connection(connection)
@app.on_event("startup")
async def add_soft_delete_column():
    """Thêm cột is_deleted cho soft delete"""
    global db_pool
    if db_pool:
        try:
            async with db_pool.acquire() as conn:
             
                await conn.execute("""
                    DO $$ 
                    BEGIN
                        IF NOT EXISTS (SELECT 1 FROM information_schema.columns 
                                       WHERE table_name = 'threads' AND column_name = 'is_deleted') THEN
                            ALTER TABLE threads ADD COLUMN is_deleted BOOLEAN DEFAULT FALSE;
                        END IF;
                    END $$;
                """)
                
                await conn.execute("""
                    DO $$ 
                    BEGIN
                        IF NOT EXISTS (SELECT 1 FROM information_schema.columns 
                                       WHERE table_name = 'messages' AND column_name = 'is_deleted') THEN
                            ALTER TABLE messages ADD COLUMN is_deleted BOOLEAN DEFAULT FALSE;
                        END IF;
                    END $$;
                """)
                
                logger.info("Soft delete columns added successfully")
        except Exception as e:
            logger.error(f"Error adding soft delete columns: {e}")