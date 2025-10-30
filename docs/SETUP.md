# Setup Guide

Complete setup instructions for the LangGraph + Redis workshop.

## 📋 Prerequisites Checklist

Before starting the workshop, ensure you have:

- [ ] Python 3.10 or higher installed
- [ ] Docker and Docker Compose installed
- [ ] Git installed
- [ ] LLM API key (OpenAI **or** Anthropic)
- [ ] Text editor or IDE (VS Code, PyCharm, etc.)
- [ ] `uv` package manager (recommended, or use pip)

## 🔑 Required API Keys

### Option 1: Anthropic Claude (Recommended)

1. **Create Account**: Visit [console.anthropic.com](https://console.anthropic.com/)
2. **Get API Key**:
   - Navigate to "API Keys" section
   - Click "Create Key"
   - Copy the key (starts with `sk-ant-...`)
3. **Pricing**:
   - Claude 3.5 Sonnet: $3 per million input tokens
   - Free credits available for new accounts

### Option 2: OpenAI GPT

1. **Create Account**: Visit [platform.openai.com](https://platform.openai.com/)
2. **Get API Key**:
   - Go to "API keys" in settings
   - Click "Create new secret key"
   - Copy the key (starts with `sk-...`)
3. **Pricing**:
   - GPT-4: $10 per million input tokens
   - GPT-3.5-turbo: $0.50 per million input tokens
   - New accounts get $5 free credit

### Docker (Required for Local Redis)

**Install Docker:**

- **macOS**: Download [Docker Desktop for Mac](https://docs.docker.com/desktop/install/mac-install/)
- **Windows**: Download [Docker Desktop for Windows](https://docs.docker.com/desktop/install/windows-install/)
- **Linux**: Follow [Docker Engine installation](https://docs.docker.com/engine/install/)

**Verify Docker installation:**
```bash
docker --version
docker-compose --version
```

## 🚀 Local Setup

### Step 1: Clone Repository

```bash
git clone https://github.com/EconoBen/langgraph-redis-workshop.git
cd langgraph-redis-workshop
```

### Step 2: Start Redis with Docker

```bash
# Start Redis container in the background
docker-compose up -d

# Verify Redis is running
docker-compose ps
```

Expected output:
```
NAME                          STATUS
langgraph-workshop-redis      Up (healthy)
```

### Step 3: Create Virtual Environment

**Option A: Using `uv` (Recommended)**
```bash
uv venv --python python3.12
source .venv/bin/activate
```

**Option B: Using standard Python venv**

**macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows:**
```cmd
python -m venv .venv
.venv\Scripts\activate
```

### Step 4: Install Dependencies

**With `uv` (faster):**
```bash
uv pip install -r requirements.txt
```

**With `pip`:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Verify installation:**
```bash
python -c "import langgraph; print(f'LangGraph {langgraph.__version__}')"
```

### Step 5: Configure Environment Variables

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your credentials
nano .env  # or use your preferred editor (code .env, vim .env, etc.)
```

**.env Configuration:**
```bash
# LLM Provider (choose one)
# Option 1: Anthropic
ANTHROPIC_API_KEY=sk-ant-your-key-here

# Option 2: OpenAI
# OPENAI_API_KEY=sk-your-key-here

# Local Redis (default)
REDIS_URL=redis://localhost:6379

# Optional: Set default LLM provider
DEFAULT_LLM_PROVIDER=anthropic  # or "openai"
```

### Step 6: Verify Setup

Test your Redis connection:
```bash
python -c "
from redis import Redis
client = Redis.from_url('redis://localhost:6379')
client.ping()
print('✅ Redis connected!')
"
```

Test your LLM provider:
```bash
python -c "
from dotenv import load_dotenv
load_dotenv()
import os
print(f'✅ API Key loaded: {os.getenv(\"ANTHROPIC_API_KEY\", \"NOT_SET\")[:20]}...')
"
```

### Step 7: Start Jupyter

```bash
jupyter notebook
```

Your browser should open to `http://localhost:8888`. Navigate to the `notebooks/` directory and open:
1. `01_memory_implementation.ipynb`
2. `02_redis_caching.ipynb`
3. `03_cost_optimization.ipynb`

## 📦 Dependency Overview

### Core Libraries

```txt
langgraph>=0.2.0          # Agent orchestration framework
langchain>=0.3.0          # LLM integration layer
langchain-anthropic       # Claude models support
langchain-openai          # GPT models support
langchain-redis           # Redis caching integration
```

### Memory & Storage

```txt
langmem                   # LangMem SDK for memory management
redis>=5.0.0              # Redis client
upstash-redis            # Upstash SDK (optional)
```

### Utilities

```txt
python-dotenv            # Environment variable management
jupyter                  # Notebook support
ipywidgets               # Interactive widgets
matplotlib               # Visualization
```

See [requirements.txt](requirements.txt) for complete list with pinned versions.

## 🧪 Testing Your Setup

### Test 1: LLM Connection

**Anthropic:**
```python
from langchain_anthropic import ChatAnthropic
import os

llm = ChatAnthropic(
    model="claude-3-5-sonnet-20241022",
    api_key=os.getenv("ANTHROPIC_API_KEY")
)

response = llm.invoke("Say 'Setup successful!'")
print(response.content)  # Should print: Setup successful!
```

**OpenAI:**
```python
from langchain_openai import ChatOpenAI
import os

llm = ChatOpenAI(
    model="gpt-4",
    api_key=os.getenv("OPENAI_API_KEY")
)

response = llm.invoke("Say 'Setup successful!'")
print(response.content)  # Should print: Setup successful!
```

### Test 2: Redis Connection

```python
from redis import Redis
import os

redis_client = Redis.from_url(
    os.getenv("REDIS_URL", "redis://localhost:6379"),
    decode_responses=True
)

# Test connection
redis_client.set("test_key", "Hello Redis!")
value = redis_client.get("test_key")
print(value)  # Should print: Hello Redis!

redis_client.delete("test_key")
print("✅ Redis connection successful")
```

### Test 3: LangGraph Import

```python
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver

print("✅ LangGraph imports successful")
```

## 🔧 Troubleshooting

### Issue: ModuleNotFoundError

**Problem:** `ModuleNotFoundError: No module named 'langgraph'`

**Solution:**
```bash
# Ensure virtual environment is activated
source venv/bin/activate  # macOS/Linux
# or
venv\Scripts\activate  # Windows

# Reinstall dependencies
pip install -r requirements.txt
```

### Issue: API Key Not Found

**Problem:** `Error: ANTHROPIC_API_KEY not set`

**Solution:**
```bash
# Verify .env file exists
ls -la .env

# Check .env contents (keys should be set)
cat .env

# Ensure environment is loaded
python -c "from dotenv import load_dotenv; load_dotenv(); import os; print(os.getenv('ANTHROPIC_API_KEY'))"
```

### Issue: Redis Connection Refused

**Problem:** `ConnectionRefusedError: [Errno 61] Connection refused`

**Solution:**
1. Check if Docker is running:
   ```bash
   docker-compose ps
   ```
2. Restart Redis container:
   ```bash
   docker-compose down
   docker-compose up -d
   ```
3. Verify Redis is listening on port 6379:
   ```bash
   docker-compose logs redis
   ```
4. Check if port is accessible:
   ```bash
   nc -zv localhost 6379
   # or
   telnet localhost 6379
   ```

### Issue: Docker Not Found

**Problem:** `docker: command not found` or `docker-compose: command not found`

**Solution:**
1. Install Docker Desktop for your platform (see Docker section above)
2. Start Docker Desktop application
3. Verify installation:
   ```bash
   docker --version
   docker-compose --version
   ```

### Issue: Rate Limiting

**Problem:** `429 Too Many Requests` from LLM API

**Solution:**
- Wait 60 seconds and retry
- Reduce request frequency in exercises
- Check API quota in provider console
- For OpenAI: Verify billing is set up

## 💡 Best Practices

### API Key Security

- ❌ **Never** commit `.env` file to Git
- ❌ **Never** hardcode API keys in notebooks
- ✅ **Always** use environment variables
- ✅ **Always** add `.env` to `.gitignore`

### Cost Management

**Estimated Workshop Costs:**
- Exercise 1: ~$0.05 (primarily testing)
- Exercise 2: ~$0.10 (with caching demonstrations)
- Exercise 3: ~$0.05 (metrics collection)
- **Total: ~$0.20** per participant

**Tips to minimize costs:**
- Use GPT-3.5-turbo instead of GPT-4 (10x cheaper)
- Use smaller context windows when possible
- Limit retry attempts
- Cache aggressively

### Redis Best Practices

- Local Redis has no limits for development
- Set TTL on cached values (default: 1 hour)
- Monitor cache hit rates
- Clean up test data after exercises
- Stop the Docker container when not in use: `docker-compose down`

## 📚 Additional Resources

### Learning Materials
- [LangGraph Quickstart](https://langchain-ai.github.io/langgraph/tutorials/introduction/)
- [Redis Caching Guide](https://redis.io/docs/latest/develop/use/patterns/caching/)
- [LangChain Memory](https://python.langchain.com/docs/modules/memory/)

### Community Support
- **LangChain Discord**: [discord.gg/langchain](https://discord.gg/langchain)
- **Redis Community**: [redis.io/community](https://redis.io/community/)
- **Workshop Issues**: [GitHub Issues](https://github.com/EconoBen/langgraph-redis-workshop/issues)

## ✅ Pre-Workshop Checklist

One day before the workshop:

- [ ] Docker Desktop is installed and running
- [ ] Redis container starts successfully (`docker-compose up -d`)
- [ ] Python 3.10+ is installed
- [ ] Test all API keys are working
- [ ] Verify Redis connection
- [ ] Run through notebook Exercise 1
- [ ] Have backup API keys ready (just in case)
- [ ] Screenshot successful test outputs
- [ ] Join workshop communication channel

## 🎓 Workshop Day

### What to Have Ready

1. **Running Services:**
   - Docker Desktop running
   - Redis container started (`docker-compose up -d`)
   - Jupyter notebook running (`jupyter notebook`)
   - Virtual environment activated

2. **Open Tabs:**
   - Jupyter notebook (http://localhost:8888)
   - LLM provider console (to monitor usage)
   - Workshop slides
   - Docker Desktop (optional, for monitoring)

3. **Tools:**
   - Stable internet connection
   - Code editor/IDE
   - Terminal window
   - Note-taking app

4. **Backups:**
   - Screenshot your .env configuration
   - Have alternative LLM provider key ready

---

**Need help?** Open an issue on [GitHub](https://github.com/EconoBen/langgraph-redis-workshop/issues) or ask in the workshop chat.

**Ready to start?** Return to [README.md](README.md) and dive into Exercise 1!
