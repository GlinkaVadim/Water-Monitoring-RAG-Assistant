# local_rag.py
import os
import torch
from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, Settings, SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.schema import TextNode
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.huggingface import HuggingFaceLLM
import logging
import sys

# ==================== PHOENIX ИНТЕГРАЦИЯ ====================
import nest_asyncio
import phoenix as px
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.resources import Resource
import time

# Применяем nest_asyncio для обработки асинхронных операций
nest_asyncio.apply()

def setup_phoenix_correct():
    """ настройка Phoenix для трассировки"""
    try:
        # Закрываем существующую сессию если есть
        try:
            existing_session = px.active_session()
            if existing_session:
                print("🔄 Закрываем существующую сессию Phoenix...")
                px.close_app()
                time.sleep(2)
        except:
            pass
        
        # Запускаем Phoenix
        print("🚀 Запуск Phoenix...")
        session = px.launch_app()
        phoenix_port = session.port
        print(f"✅ Phoenix запущен на порту {phoenix_port}")
        
        # Правильный endpoint для OTLP
        endpoint = f"http://localhost:{phoenix_port}/v1/traces"
        print(f"🌐 Используем endpoint: {endpoint}")
        
        # Настраиваем ресурс
        resource = Resource(attributes={
            "service.name": "water-monitoring-assistant",
            "version": "1.0"
        })
        
        # Создаем tracer provider
        tracer_provider = TracerProvider(resource=resource)
        
        # Настраиваем экспортер для Phoenix
        otlp_exporter = OTLPSpanExporter(
            endpoint=endpoint,
            # Важно: Phoenix ожидает protobuf по умолчанию
        )
        
        # Добавляем span processor
        span_processor = BatchSpanProcessor(otlp_exporter)
        tracer_provider.add_span_processor(span_processor)
        
        # Устанавливаем глобальный tracer provider
        trace.set_tracer_provider(tracer_provider)
        
        # Инструментируем llama-index с правильным provider
        print("🦙 Настройка инструментации LlamaIndex...")
        LlamaIndexInstrumentor().instrument(tracer_provider=tracer_provider)
        
        print("✅ Настройка завершена!")
        return session
        
    except Exception as e:
        print(f"❌ Ошибка настройки Phoenix: {e}")
        return None

def setup_phoenix_simple_correct():
    """Упрощенная, но правильная настройка"""
    try:
        # Закрываем существующие сессии
        try:
            px.close_app()
            time.sleep(1)
        except:
            pass
            
        # Запускаем Phoenix
        session = px.launch_app()
        print(f"✅ Phoenix запущен на порту {session.port}")
        
        # Минимальная инструментация - Phoenix сам настроит экспортер
        LlamaIndexInstrumentor().instrument()
        print("✅ Инструментация выполнена")
        
        return session
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return None

# Тестируем трассировку
def test_tracing_workflow():
    """Тестируем работоспособность трассировки"""
    print("\n🧪 ТЕСТ РАБОЧЕГО ПРОЦЕССА ТРАССИРОВКИ")
    
    tracer = trace.get_tracer("test_tracer")
    
    # Простая трассировка
    with tracer.start_as_current_span("simple_test") as span:
        span.set_attribute("test.type", "simple")
        span.set_attribute("test.status", "success")
        print("✅ Простая трассировка создана")
        time.sleep(0.1)
    
    # Вложенная трассировка
    with tracer.start_as_current_span("parent_operation") as parent:
        parent.set_attribute("operation.type", "complex")
        
        with tracer.start_as_current_span("child_embedding") as child1:
            child1.set_attribute("operation", "embedding_generation")
            time.sleep(0.05)
            
        with tracer.start_as_current_span("child_llm") as child2:
            child2.set_attribute("operation", "llm_inference")
            time.sleep(0.05)
        
        print("✅ Вложенная трассировка создана")
    
    # Трассировка с ошибкой
    with tracer.start_as_current_span("error_test") as span:
        try:
            raise ValueError("Тестовая ошибка для трассировки")
        except Exception as e:
            span.record_exception(e)
            span.set_status(trace.Status(trace.StatusCode.ERROR))
            print("✅ Трассировка с ошибкой создана")
    
    # Даем время для отправки
    print("⏳ Ожидание отправки трасс (2 секунды)...")
    time.sleep(2)

# Инициализируем Phoenix
try:
    print("🎯 PHOENIX ТРАССИРОВКА")
    print("=" * 60)
    
    phoenix_session = setup_phoenix_correct()
    
    if phoenix_session:
        # Тестируем трассировку
        test_tracing_workflow()
        
        print(f"\n📊 Phoenix UI доступен по адресу: http://localhost:{phoenix_session.port}")
        print("🔍 Проверяйте трассировки в веб-интерфейсе!")
    else:
        print("🔧 Пробуем упрощенную настройку...")
        phoenix_session = setup_phoenix_simple_correct()
        
except Exception as e:
    print(f"❌ Критическая ошибка инициализации Phoenix: {e}")
    phoenix_session = None

if not phoenix_session:
    print("🚨 Phoenix недоступен, работаем без мониторинга")
# ==================== КОНЕЦ ИНТЕГРАЦИИ ====================

# Загрузка переменных окружения из .env файла
load_dotenv()

# Настройка переменных окружения
HUGGINGFACEHUB_API_TOKEN = os.getenv('HUGGINGFACEHUB_API_TOKEN')
DOCUMENT_PATH = os.getenv('DOCUMENT_PATH', 'water_monitoring_recommendations.txt')
USE_CUDA = os.getenv('USE_CUDA', 'true').lower() == 'true'
TORCH_DEVICE = os.getenv('TORCH_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')

# Установка API токена для Hugging Face
if HUGGINGFACEHUB_API_TOKEN:
    os.environ['HUGGINGFACEHUB_API_TOKEN'] = HUGGINGFACEHUB_API_TOKEN
    os.environ['HF_API_TOKEN'] = HUGGINGFACEHUB_API_TOKEN
    os.environ['HUGGING_FACE_HUB_TOKEN'] = HUGGINGFACEHUB_API_TOKEN
    print("✅ Hugging Face API токен загружен из .env файла")
else:
    print("⚠️ Предупреждение: HUGGINGFACEHUB_API_TOKEN не найден в .env файла")

# Настройка логирования
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

# Проверка доступности CUDA
def setup_device():
    if USE_CUDA and torch.cuda.is_available():
        device = TORCH_DEVICE
        print(f"✅ Используется GPU: {torch.cuda.get_device_name(0)}")
        print(f"💾 Память GPU: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        device = 'cpu'
        print("⚠️ Используется CPU (CUDA недоступна или отключена в настройках)")
    
    return device

# Определение устройства
DEVICE = setup_device()

# Настройка модели эмбеддингов
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

print("Загрузка модели для эмбеддингов...")

try:
    embed_model = HuggingFaceEmbedding(
        model_name=EMBED_MODEL_NAME,
        device=DEVICE,
        trust_remote_code=True
    )
    print(f"✅ Модель эмбеддингов {EMBED_MODEL_NAME} загружена успешно!")
except Exception as e:
    print(f"⚠️ Ошибка загрузки основной модели: {e}")
    print("Попытка загрузки резервной модели...")
    EMBED_MODEL_NAME = "sentence-transformers/distiluse-base-multilingual-cased-v1"
    embed_model = HuggingFaceEmbedding(
        model_name=EMBED_MODEL_NAME,
        device=DEVICE,
        trust_remote_code=True
    )
    print(f"✅ Резервная модель эмбеддингов {EMBED_MODEL_NAME} загружена успешно!")

# Настройка языковой модели 
LLM_MODEL_NAME = "IlyaGusev/saiga_llama3_8b"

print("Загрузка языковой модели...")

# Упрощенная конфигурация
if DEVICE == 'cuda':
    model_kwargs = {
        "torch_dtype": torch.float16,
        "low_cpu_mem_usage": True,
        "load_in_8bit": True,
        "max_memory": {0: "10GB"}
    }
else:
    model_kwargs = {
        "torch_dtype": torch.float32,
        "low_cpu_mem_usage": True
    }

try:
    llm = HuggingFaceLLM(
        model_name=LLM_MODEL_NAME,
        tokenizer_name=LLM_MODEL_NAME,
        context_window=2048,
        max_new_tokens=512,
        model_kwargs=model_kwargs,
        generate_kwargs={
            "temperature": 0.1,
            "do_sample": True,
            "repetition_penalty": 1.1,
        },
        tokenizer_kwargs={
            "trust_remote_code": True
        },
        device_map="auto" if DEVICE == 'cuda' else None
    )
    print(f"✅ Языковая модель {LLM_MODEL_NAME} загружена успешно!")
except Exception as e:
    print(f"⚠️ Ошибка загрузки языковой модели: {e}")
    print("Попытка загрузки более легкой модели...")
    
    LLM_MODEL_NAME = "IlyaGusev/saiga_mistral_7b"
    
    if DEVICE == 'cuda':
        model_kwargs = {
            "torch_dtype": torch.float16,
            "load_in_8bit": True,
        }
    else:
        model_kwargs = {
            "torch_dtype": torch.float32,
        }
    
    llm = HuggingFaceLLM(
        model_name=LLM_MODEL_NAME,
        tokenizer_name=LLM_MODEL_NAME,
        context_window=2048,
        max_new_tokens=512,
        model_kwargs=model_kwargs,
        generate_kwargs={
            "temperature": 0.1,
            "do_sample": True,
            "repetition_penalty": 1.1,
        },
        tokenizer_kwargs={
            "trust_remote_code": True
        },
        device_map="auto" if DEVICE == 'cuda' else None
    )
    print(f"✅ Резервная языковая модель {LLM_MODEL_NAME} загружена успешно!")

# Глобальные настройки
Settings.llm = llm
Settings.embed_model = embed_model
Settings.chunk_size = 512

print("✅ Все модели загружены успешно!")
print("\n🔧 Конфигурация системы:")
print(f"   - Модель эмбеддингов: {EMBED_MODEL_NAME}")
print(f"   - Языковая модель: {LLM_MODEL_NAME}")
print(f"   - Устройство: {DEVICE}")
print(f"   - Контекстное окно: {Settings.context_window}")
print(f"   - Размер чанка: {Settings.chunk_size}")

if phoenix_session:
    print(f"   - 📊 Phoenix активен: http://localhost:{phoenix_session.port}")

# Дополнительно: тестирование работы моделей
print("\n🧪 Тестирование моделей...")

# Тест эмбеддингов
try:
    test_embeddings = embed_model.get_text_embedding("тестовый текст")
    print(f"✅ Эмбеддинги работают (размер вектора: {len(test_embeddings)})")
except Exception as e:
    print(f"⚠️ Ошибка тестирования эмбеддингов: {e}")

# Тест языковой модели (короткий запрос)
try:
    test_response = llm.complete("Привет")
    print(f"✅ Языковая модель работает: получен ответ длиной {len(test_response.text)} символов")
except Exception as e:
    print(f"⚠️ Ошибка тестирования языковой модели: {e}")

print("\n🎯 Система готова к работе!")

# Загрузка документа
def load_document():
    """Загрузка и обработка документа"""
    try:
        document_path = 'water_monitoring_recommendations.txt'
        
        if not os.path.exists(document_path):
            print(f"❌ Файл {document_path} не найден в текущей директории.")
            print("📁 Доступные файлы:")
            for file in os.listdir('.'):
                print(f"   - {file}")
            return None
            
        print(f"✅ Найден файл: {document_path}")
        
        documents = SimpleDirectoryReader(input_files=[document_path]).load_data()
        print(f"✅ Документ загружен: {len(documents)} страниц")
        return documents
        
    except Exception as e:
        print(f"❌ Ошибка загрузки документа: {e}")
        return None

# Создание индекса документа
def create_document_index(documents):
    """Создание векторного индекса документа"""
    try:
        index = VectorStoreIndex.from_documents(
            documents,
            embed_model=embed_model,
            show_progress=True
        )
        print("✅ Векторный индекс документа создан успешно!")
        return index
    except Exception as e:
        print(f"❌ Ошибка создания индекса: {e}")
        return None

# Создание ассистента
def create_assistant(index):
    """Создание ассистента для ответов на вопросы"""
    try:
        query_engine = index.as_query_engine(
            llm=llm,
            similarity_top_k=3,
            response_mode="compact"
        )
        print("✅ Ассистент создан успешно!")
        return query_engine
    except Exception as e:
        print(f"❌ Ошибка создания ассистента: {e}")
        return None

# Упрощенная версия ассистента
def create_simple_assistant(index):
    """Создание простого ассистента"""
    try:
        query_engine = index.as_query_engine(
            llm=llm,
            similarity_top_k=3
        )
        print("✅ Ассистент создан успешно!")
        return query_engine
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return None

# ==================== ФИЛЬТРАЦИЯ ЗАПРОСОВ ====================

class QueryFilter:
    """Класс для фильтрации входящих запросов"""
    
    def __init__(self):
        # ОЧЕНЬ ОБЩИЕ ключевые слова, которые точно есть в документе
        self.document_keywords = [
            # Основные темы из документа о водном мониторинге
            'мониторинг', 'водный', 'берег', 'река', 'озеро', 'водоем', 'акватория',
            'аэросъемка', 'дроны', 'беспилотник', 'снимки', 'фотограмметрия',
            'лидар', 'гидролог', 'эколог', 'донный', 'береговой', 'побережье',
            'размыв', 'абразия', 'осадки', 'наносы', 'эрозия', 'седиментация',
            'заиление', 'обмеление', 'гидрохимический', 'качество воды',
            'загрязнение', 'мутность', 'прозрачность', 'температура', 'соленость',
            'глубина', 'уровень', 'расход', 'скорость', 'течение',
            'гидрометрический', 'геодезический', 'топографический', 'картографический',
            'полетное задание', 'маршрутная съемка', 'ортофотоплан'
        ]
        
        # ТОЛЬКО явно нерелевантные темы, которых точно нет в документе
        self.clearly_irrelevant = [
            'погода на завтра', 'прогноз погоды', 'когда дождь', 'когда снег',
            'рыбалка', 'клев рыбы', 'удочка', 'спиннинг',
            'отдых на пляже', 'купание', 'пляжный отдых',
            'питьевая вода', 'водопровод', 'канализация',
            'гидроэлектростанция', 'гэс', 'плотина',
            'корабль', 'яхта', 'катер', 'судоходство',
            'финансы', 'бюджет', 'стоимость', 'цена', 'закупка',
            'личная жизнь', 'семья', 'отношения', 'любовь',
            'политика', 'правительство', 'министерство',
            'спорт', 'игры', 'развлечения', 'кино', 'музыка'
        ]
        
        # Общие вопросы, на которые можно ответить без документа
        self.general_questions = {
            'привет': 'Здравствуйте! Я ассистент по мониторингу водных объектов. Задайте вопрос по теме мониторинга берегов, рек, озер или методов исследований.',
            'как дела': 'Спасибо, всё хорошо! Готов помочь с вопросами по мониторингу водных объектов.',
            'чем занимаешься': 'Я помогаю с вопросами по мониторингу водных объектов: береговые процессы, гидрологические измерения, экологический мониторинг и методы исследований.',
            'что ты умеешь': 'Я могу ответить на вопросы по документации о мониторингу водных объектов, включая методы аэросъемки, гидрологические исследования и экологический контроль.',
            'помощь': 'Я специализируюсь на мониторинге водных объектов. Задайте вопрос по методам исследований, оборудованию или процессам мониторинга.',
        }

    def is_relevant_query(self, query):
        """Проверяет, может ли запрос быть обработан на основе документа"""
        query_lower = query.lower().strip()
        
        # Проверяем общие вопросы
        if query_lower in self.general_questions:
            return "general"
        
        # Проверяем явно нерелевантные темы
        for irrelevant in self.clearly_irrelevant:
            if irrelevant in query_lower:
                return "irrelevant"
        
        # ОСНОВНОЙ ПРИНЦИП: пропускаем ВСЕ запросы, кроме явно нерелевантных
        # Это позволяет обрабатывать любые вопросы, которые могут быть в документе
        return "relevant"

    def get_filter_response(self, query):
        """Возвращает ответ в зависимости от типа запроса"""
        query_lower = query.lower().strip()
        query_type = self.is_relevant_query(query)
        
        if query_type == "general":
            return self.general_questions[query_lower], "general"
        
        elif query_type == "irrelevant":
            response = """Этот вопрос не относится к мониторингу водных объектов.

Я могу помочь с вопросами о:
• Методах мониторинга берегов и водоемов
• Гидрологических и экологических исследованиях  
• Оборудовании для аэросъемки и измерений
• Береговых процессах и донных отложениях

Задайте вопрос, и я поищу информацию в технической документации."""
            return response, "irrelevant"
        
        else:  # relevant - пропускаем ВСЕ остальные запросы
            return None, "relevant"

# Глобальный фильтр
query_filter = QueryFilter()


# Функция для вопросов
def ask_assistant_with_filter(query_engine, question):
    """Функция для вопросов с фильтрацией и улучшенной трассировкой"""
    try:
        # Фильтрация запроса
        filter_response, query_type = query_filter.get_filter_response(question)
        
        # Трассировка фильтрации
        tracer = trace.get_tracer("assistant_tracer")
        with tracer.start_as_current_span("query_filter") as span:
            if span.is_recording():
                span.set_attribute("original_question", question)
                span.set_attribute("query_type", query_type)
                span.set_attribute("filter_applied", True)
        
        # Если фильтр вернул готовый ответ
        if filter_response:
            print(f"\n🎯 Вопрос: {question}")
            print(f"📋 Тип: {query_type}")
            print("✅ Ответ фильтра:")
            return filter_response
        
        # Иначе обрабатываем через ассистента
        print(f"\n🧠 Вопрос: {question}")
        print(f"📋 Тип: {query_type}")
        print("⏳ Обработка ассистентом...")
        
        full_prompt = f"""Ответь на вопрос на основе документа о мониторинге водных объектов.

Вопрос: {question}

Ответь по существу. Если информации нет в документе, скажи об этом.

Ответ:"""
        
        with tracer.start_as_current_span("assistant_query") as span:
            if span.is_recording():
                span.set_attribute("question", question)
                span.set_attribute("model", LLM_MODEL_NAME)
                span.set_attribute("component", "llama_index")
                span.set_attribute("query_type", query_type)
            
            response = query_engine.query(full_prompt)
            answer = str(response).strip()
            
            if span.is_recording():
                span.set_attribute("answer_length", len(answer))
                span.set_attribute("has_answer", len(answer) > 0)
                span.set_attribute("response_success", True)
        
        # Базовая проверка качества ответа
        if len(answer) < 50 or "обработки АФС" in answer or "лицензии ФСБ" in answer:
            print("⚠️ Ответ кажется общим, пробуем уточнить...")
            
            with tracer.start_as_current_span("clarify_query") as span:
                clarify_prompt = f"""Найди в документе конкретную информацию по вопросу: "{question}"

Если есть конкретные данные, методы, этапы или рекомендации - приведи их.
Если информации нет, напиши "Информация не найдена в документе".

Конкретный ответ:"""
                
                if span.is_recording():
                    span.set_attribute("retry_attempt", 1)
                    span.set_attribute("reason", "low_quality_answer")
                
                response = query_engine.query(clarify_prompt)
                answer = str(response).strip()
        
        print("✅ Ответ готов!")
        
        if phoenix_session:
            print("📊 Запрос записан в Phoenix для анализа")
            time.sleep(1)
        
        return answer
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        
        tracer = trace.get_tracer("assistant_tracer")
        with tracer.start_as_current_span("query_error") as span:
            if span.is_recording():
                span.set_attribute("error", str(e))
                span.set_attribute("component", "llama_index")
                span.record_exception(e)
                span.set_status(trace.Status(trace.StatusCode.ERROR, str(e)))
        
        return f"Ошибка обработки запроса: {str(e)}"

# Основная функция
def main():
    """Основная функция работы ассистента"""
    print("\n" + "="*50)
    print("🌊 АССИСТЕНТ ПО МОНИТОРИНГУ ВОДНЫХ ОБЪЕКТОВ")
    print("="*50)
    
    # Проверяем статус Phoenix
    if phoenix_session:
        print(f"📊 Phoenix порт: {phoenix_session.port}")
        check_phoenix_status()
    else:
        print("🔧 Phoenix неактивен - работаем без мониторинга")
    
    # Загружаем документ
    documents = load_document()
    if not documents:
        return
    
    # Создаем индекс
    index = create_document_index(documents)
    if not index:
        return
    
    # Создаем ассистента
    assistant = create_assistant(index)
    if not assistant:
        print("🔄 Пробуем простую конфигурацию...")
        assistant = create_simple_assistant(index)
        if not assistant:
            print("❌ Не удалось создать ассистента.")
            return
    
    print("\n💬 Ассистент готов к работе!")
    print("❌ Для выхода: 'выход'")
    print("-" * 50)
    
    while True:
        try:
            question = input("\n🎯 Ваш вопрос: ").strip()
            
            if question.lower() in ['выход', 'exit', 'quit', 'q']:
                print("👋 До свидания!")
                break
            
            if not question:
                continue
            
            answer = answer = ask_assistant_with_filter(assistant, question)
            
            print("\n💧 Ответ:")
            print("-" * 40)
            print(answer)
            print("-" * 40)
            
        except KeyboardInterrupt:
            print("\n👋 До свидания!")
            break
        except Exception as e:
            print(f"❌ Ошибка: {e}")

# Быстрый тест
def quick_test(index):
    """Быстрый тест работы системы"""
    print("\n🧪 Быстрый тест...")
    
    assistant = create_simple_assistant(index)
    if not assistant:
        return
    
    test_questions = [
        "Какие цели мониторинга берегов?",
        "Что такое полетное задание?",
        "Какие методы используются?"
    ]
    
    for question in test_questions:
        print(f"\n❓ {question}")
        answer = answer = ask_assistant_with_filter(assistant, question)
        print(f"💡 {answer[:200]}..." if len(answer) > 200 else f"💡 {answer}")
        print("-" * 50)

def check_phoenix_status():
    """Проверка статуса Phoenix"""
    if phoenix_session is None:
        print("❌ Phoenix не запущен")
        return False
    
    try:
        import requests
        response = requests.get(f"http://localhost:{phoenix_session.port}/health")
        if response.status_code == 200:
            print("✅ Phoenix работает корректно")
            return True
        else:
            print(f"⚠️ Phoenix отвечает с кодом {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Не удалось подключиться к Phoenix: {e}")
        return False

def verify_phoenix_integration():
    """Проверка интеграции с Phoenix"""
    if not phoenix_session:
        print("❌ Phoenix не активен")
        return False
    
    try:
        import requests
        
        # Проверяем доступность эндпоинтов
        endpoints = [
            f"http://localhost:{phoenix_session.port}",
            f"http://localhost:{phoenix_session.port}/v1/traces", 
            f"http://localhost:{phoenix_session.port}/api/v1/spans"
        ]
        
        for endpoint in endpoints:
            try:
                response = requests.get(endpoint, timeout=5)
                print(f"✅ {endpoint} - доступен (код: {response.status_code})")
            except Exception as e:
                print(f"❌ {endpoint} - недоступен: {e}")
        
        # Создаем тестовую трассировку для проверки
        tracer = trace.get_tracer("verification_tracer")
        with tracer.start_as_current_span("phoenix_verification_test") as span:
            span.set_attribute("verification.test", True)
            span.set_attribute("service.name", "water-monitoring-assistant")
        
        print("⏳ Ожидание отправки тестовой трассировки...")
        time.sleep(2)
        
        print("\n🌐 Откройте в браузере для проверки:")
        print(f"   http://localhost:{phoenix_session.port}")
        print("\n📋 Ищите спаны с именами:")
        print("   - phoenix_verification_test")
        print("   - simple_test") 
        print("   - assistant_query")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка проверки: {e}")
        return False


if __name__ == "__main__":
    # Сначала загружаем документ
    documents = load_document()
    if not documents:
        exit()
    
    index = create_document_index(documents)
    if not index:
        exit()
    if phoenix_session:
        verify_phoenix_integration()
    
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        quick_test(index)
    else:
        main()