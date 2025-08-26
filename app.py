from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional
import os
import gc
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)
CORS(app)

# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ICHoldingDataLoader:
    """JSON veri setini yükleyici sınıf"""
    
    def __init__(self, json_file_path: str = 'C:\\Users\\Nisa Canbolat\\Desktop\\chatbot_project\\chatbot_project\\data\\veri.json'):
        self.json_file_path = json_file_path
        self.data = self.load_data()
    
    def load_data(self) -> Dict:
        """JSON dosyasından veri yükle"""
        try:
            with open(self.json_file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
                logger.info(f"✅ Veri seti başarıyla yüklendi: {self.json_file_path}")
                return data
        except FileNotFoundError:
            logger.error(f"❌ JSON dosyası bulunamadı: {self.json_file_path}")
            return self.get_default_data()
        except json.JSONDecodeError as e:
            logger.error(f"❌ JSON parse hatası: {e}")
            return self.get_default_data()
        except Exception as e:
            logger.error(f"❌ Veri yükleme hatası: {e}")
            return self.get_default_data()
    
    def get_default_data(self) -> Dict:
        """Varsayılan minimal veri seti"""
        return {
            "company_info": {
                "name": "IC Holding",
                "description": "Çok sektörlü holding şirketi"
            },
            "contact": {
                "phone": "+90 212 555 0000",
                "email": "info@icholding.com.tr"
            },
            "faq": []
        }
    
    def search_in_data(self, query: str) -> List[Dict]:
        """Veri setinde arama yap - DÜZELTİLDİ"""
        try:
            query_lower = query.lower()
            results = []
            
            # FAQ'lerde ara
            if "faq" in self.data and isinstance(self.data["faq"], list):
                for item in self.data["faq"]:
                    # Güvenli kontrol - item'ın dict olduğundan emin ol
                    if not isinstance(item, dict):
                        continue
                        
                    question = item.get("question", "")
                    answer = item.get("answer", "")
                    keywords = item.get("keywords", [])
                    
                    # String kontrolü
                    if not isinstance(question, str):
                        question = str(question) if question else ""
                    if not isinstance(answer, str):
                        answer = str(answer) if answer else ""
                    if not isinstance(keywords, list):
                        keywords = []
                    
                    # Arama kontrolü
                    if (query_lower in question.lower() or 
                        query_lower in answer.lower() or
                        any(str(keyword).lower() in query_lower for keyword in keywords)):
                        
                        results.append({
                            "type": "faq",
                            "question": question,
                            "answer": answer,
                            "confidence": 0.9
                        })
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Arama hatası: {e}")
            return []

class HuggingFaceICChatbot:
    def __init__(self, json_file_path: str = 'C:\\Users\\Nisa Canbolat\\Desktop\\chatbot_project\\chatbot_project\\data\\veri.json'):
        """Hugging Face modelli chatbot inizializasyonu"""
        logger.info("🚀 Hugging Face IC Holding Chatbot başlatılıyor...")
        
        # JSON veri yükleyici
        self.data_loader = ICHoldingDataLoader(json_file_path)
        
        # GPU kullanımı kontrolü
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"🖥️ Cihaz: {self.device}")
        
        # Model ayarları
        self.models = {}
        self.tokenizers = {}
        self.conversation_history = {}
        
        # Kullanılabilir modeller
        self.available_models = {
            "turkish_gpt": "ytu-ce-cosmos/turkish-gpt2-large",  # Türkçe özelleştirilmiş
            "multilingual": "microsoft/DialoGPT-medium",        # Çok dilli diyalog
            "efficient": "distilgpt2",                         # Hafif model
            "gemma": "google/gemma-2b-it",                     # Google'ın küçük modeli
            "phi": "microsoft/phi-2"                           # Microsoft'un küçük modeli
        }
        
        # Varsayılan model
        self.current_model = "turkish_gpt"
        
        # Modeli yükle
        self.load_model(self.current_model)
        
    def load_model(self, model_name: str):
        """Seçili modeli yükle"""
        try:
            model_path = self.available_models.get(model_name, self.available_models["efficient"])
            
            logger.info(f"📥 Model yükleniyor: {model_path}")
            
            # Tokenizer yükle
            self.tokenizers[model_name] = AutoTokenizer.from_pretrained(
                model_path,
                padding_side='left',
                trust_remote_code=True
            )
            
            # Pad token yoksa eos token'ı kullan
            if self.tokenizers[model_name].pad_token is None:
                self.tokenizers[model_name].pad_token = self.tokenizers[model_name].eos_token
            
            # Model yükle (düşük bellek kullanımı için)
            self.models[model_name] = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                low_cpu_mem_usage=True,
                trust_remote_code=True
            )
            
            # CPU kullanıyorsak modeli CPU'ya taşı
            if self.device == "cpu":
                self.models[model_name] = self.models[model_name].to("cpu")
            
            logger.info(f"✅ Model başarıyla yüklendi: {model_name}")
            
        except Exception as e:
            logger.error(f"❌ Model yükleme hatası ({model_name}): {e}")
            # Fallback olarak daha basit bir model dene
            if model_name != "efficient":
                logger.info("🔄 Fallback model deneniyor...")
                self.load_model("efficient")
            else:
                raise Exception("Hiçbir model yüklenemedi!")
    
    def create_system_prompt(self) -> str:
        """Sistem prompt'u JSON verisinden oluştur"""
        try:
            data = self.data_loader.data
            
            # Şirket bilgileri - güvenli erişim
            company_info = data.get("company_info", {})
            if not isinstance(company_info, dict):
                company_info = {}
                
            contact_info = data.get("contact", {})
            if not isinstance(contact_info, dict):
                contact_info = {}
            
            # FAQ örnekleri (ilk 3'ü)
            faq_examples = ""
            if "faq" in data and isinstance(data["faq"], list):
                faq_examples = "\n\nÖRNEK SORULAR:\n"
                for i, faq in enumerate(data["faq"][:3]):
                    if isinstance(faq, dict):
                        question = faq.get('question', '')
                        answer = faq.get('answer', '')
                        if question and answer:
                            faq_examples += f"S: {question}\nC: {answer}\n"
            
            return f"""Sen IC Holding'in AI asistanısın. Görevin şirket hakkında yararlı bilgiler vermek.

ŞİRKET: {company_info.get('name', 'IC Holding')}
AÇIKLAMA: {company_info.get('description', '')}
TELEFON: {contact_info.get('phone', '')}
EMAIL: {contact_info.get('email', '')}

{faq_examples}

KURALLAR:
- Sadece IC Holding hakkında konuş
- Kısa ve net yanıtlar ver
- Türkçe kullan
- Bilmediğin konularda iletişim bilgilerini ver

İnsan: """
        
        except Exception as e:
            logger.error(f"❌ Sistem prompt hatası: {e}")
            return """Sen IC Holding'in AI asistanısın. Şirket hakkında yardımcı ol.

İnsan: """

    def generate_response_with_hf(self, user_message: str, conversation_id: str = None) -> Dict:
        """Hugging Face modeli ile yanıt üret - DÜZELTİLDİ"""
        try:
            # Önce veri setinde ara
            search_results = self.data_loader.search_in_data(user_message)
            
            # Eğer veri setinde tam eşleşme varsa direkt döndür
            if search_results and len(search_results) > 0:
                best_result = search_results[0]
                # Güvenli erişim
                if isinstance(best_result, dict):
                    return {
                        "response": best_result.get('answer', 'Cevap bulunamadı'),
                        "source": "knowledge_base",
                        "confidence": 0.95
                    }
            
            # Model kontrolü
            if self.current_model not in self.models or self.current_model not in self.tokenizers:
                logger.warning(f"Model {self.current_model} yüklü değil, fallback kullanılacak")
                return {"error": "Model not loaded"}
            
            # Model ile yanıt üret
            model = self.models[self.current_model]
            tokenizer = self.tokenizers[self.current_model]
            
            # Prompt hazırla
            system_prompt = self.create_system_prompt()
            
            # Konuşma geçmişini ekle (son 2 mesaj)
            history = self.conversation_history.get(conversation_id, [])
            context = ""
            
            for msg_pair in history[-2:]:
                if isinstance(msg_pair, dict):
                    user_msg = msg_pair.get('user', '')
                    assistant_msg = msg_pair.get('assistant', '')
                    context += f"İnsan: {user_msg}\nAsistan: {assistant_msg}\n"
            
            full_prompt = f"{system_prompt}{context}{user_message}\nAsistan:"
            
            # Token'lara çevir
            inputs = tokenizer.encode(full_prompt, return_tensors="pt", max_length=512, truncation=True)
            
            if self.device == "cuda" and torch.cuda.is_available():
                inputs = inputs.to(self.device)
            
            # Yanıt üret
            with torch.no_grad():
                outputs = model.generate(
                    inputs,
                    max_new_tokens=150,
                    min_new_tokens=10,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.2,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    no_repeat_ngram_size=3
                )
            
            # Yanıtı decode et
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Sadece yeni üretilen kısmı al
            response = generated_text[len(tokenizer.decode(inputs[0], skip_special_tokens=True)):].strip()
            
            # Yanıtı temizle
            response = self.clean_response(response)
            
            # Konuşma geçmişini güncelle
            if conversation_id:
                if conversation_id not in self.conversation_history:
                    self.conversation_history[conversation_id] = []
                
                self.conversation_history[conversation_id].append({
                    "user": user_message,
                    "assistant": response
                })
                
                # Bellek yönetimi - sadece son 5 mesajı tut
                if len(self.conversation_history[conversation_id]) > 5:
                    self.conversation_history[conversation_id] = self.conversation_history[conversation_id][-5:]
            
            return {
                "response": response,
                "source": "huggingface_model",
                "model": self.current_model,
                "confidence": 0.8
            }
            
        except Exception as e:
            logger.error(f"HuggingFace model hatası: {e}")
            return {"error": str(e)}
    
    def clean_response(self, response: str) -> str:
        """Yanıtı temizle ve düzenle"""
        try:
            # Gereksiz kısımları temizle
            response = response.replace("İnsan:", "").replace("Asistan:", "")
            
            # Çok uzun yanıtları kısalt
            sentences = response.split('.')
            if len(sentences) > 4:
                response = '. '.join(sentences[:3]) + '.'
            
            # Boş yanıt kontrolü
            if not response.strip() or len(response.strip()) < 10:
                return "Bu konuda size nasıl yardımcı olabilirim? Lütfen daha spesifik bir soru sorun."
            
            return response.strip()
            
        except Exception as e:
            logger.error(f"Response cleaning error: {e}")
            return "Size nasıl yardımcı olabilirim?"
    
    def get_fallback_response(self, user_message: str) -> Dict:
        """JSON verisine dayalı fallback sistem - DÜZELTİLDİ"""
        try:
            user_message_lower = user_message.lower()
            
            # Önce veri setinde arama yap
            search_results = self.data_loader.search_in_data(user_message)
            
            if search_results and len(search_results) > 0:
                best_result = search_results[0]
                if isinstance(best_result, dict):
                    return {
                        "response": f"**{best_result.get('question', '')}**\n\n{best_result.get('answer', '')}",
                        "source": "json_search",
                        "intent": "faq_match",
                        "confidence": best_result.get('confidence', 0.8)
                    }
            
            # Temel intent detection
            data = self.data_loader.data
            contact = data.get("contact", {}) if isinstance(data.get("contact"), dict) else {}
            company_info = data.get("company_info", {}) if isinstance(data.get("company_info"), dict) else {}
            
            if any(word in user_message_lower for word in ["merhaba", "selam", "iyi günler", "hello", "hi"]):
                return {
                    "response": f"Merhaba! {company_info.get('name', 'IC Holding')} AI asistanına hoş geldiniz. Size nasıl yardımcı olabilirim? 🏢",
                    "source": "fallback",
                    "intent": "greeting"
                }
            
            if any(word in user_message_lower for word in ["hakkında", "nedir", "kimsiniz", "şirket", "about"]):
                return {
                    "response": f"{company_info.get('name', 'IC Holding')} - {company_info.get('description', 'Çok sektörlü holding şirketi')}\n\nDaha detaylı bilgi için: {contact.get('phone', 'İletişim bilgisi mevcut değil')}",
                    "source": "fallback",
                    "intent": "company_info"
                }
            
            if any(word in user_message_lower for word in ["iletişim", "telefon", "adres", "email", "contact"]):
                response_text = "📞 **İletişim Bilgileri:**\n\n"
                for key, value in contact.items():
                    if key == "phone":
                        response_text += f"**Telefon:** {value}\n"
                    elif key == "email":
                        response_text += f"**E-posta:** {value}\n"
                    elif key == "address":
                        response_text += f"**Adres:** {value}\n"
                    elif key == "website":
                        response_text += f"**Website:** {value}\n"
                
                return {
                    "response": response_text,
                    "source": "fallback",
                    "intent": "contact"
                }
            
            return {
                "response": f"Bu konuda size yardımcı olamadım. {company_info.get('name', 'IC Holding')} hakkında başka sorularınız varsa lütfen sorun.\n\n📞 İletişim: {contact.get('phone', 'İletişim bilgisi mevcut değil')}",
                "source": "fallback",
                "intent": "unknown"
            }
            
        except Exception as e:
            logger.error(f"Fallback response error: {e}")
            return {
                "response": "Teknik bir sorun yaşıyoruz. Lütfen daha sonra tekrar deneyin.",
                "source": "fallback",
                "intent": "error"
            }
    
    def generate_response(self, user_message: str, session_id: str = None) -> Dict:
        """Ana yanıt üretme fonksiyonu"""
        try:
            # Önce HuggingFace modeli dene
            response = self.generate_response_with_hf(user_message, session_id)
            
            if "error" not in response and response.get("response"):
                return {
                    "status": "success",
                    "bot_response": response["response"],
                    "metadata": {
                        "source": response["source"],
                        "model": response.get("model", self.current_model),
                        "confidence": response.get("confidence", 0.8),
                        "device": self.device
                    }
                }
            
            # Fallback sistem
            response = self.get_fallback_response(user_message)
            return {
                "status": "success",
                "bot_response": response["response"],
                "metadata": {
                    "source": response["source"],
                    "intent": response.get("intent", "unknown"),
                    "confidence": response.get("confidence", 0.7)
                }
            }
            
        except Exception as e:
            logger.error(f"Response generation error: {e}")
            return {
                "status": "error",
                "bot_response": "Teknik bir sorun yaşıyoruz. Lütfen daha sonra tekrar deneyin.",
                "error": str(e)
            }
    
    def switch_model(self, model_name: str) -> bool:
        """Model değiştir"""
        try:
            if model_name in self.available_models:
                if model_name not in self.models:
                    self.load_model(model_name)
                self.current_model = model_name
                logger.info(f"✅ Model değiştirildi: {model_name}")
                return True
            return False
        except Exception as e:
            logger.error(f"Model değiştirme hatası: {e}")
            return False
    
    def get_model_info(self) -> Dict:
        """Model bilgilerini döndür"""
        try:
            return {
                "current_model": self.current_model,
                "available_models": list(self.available_models.keys()),
                "loaded_models": list(self.models.keys()),
                "device": self.device,
                "memory_usage": self.get_memory_usage()
            }
        except Exception as e:
            logger.error(f"Model info error: {e}")
            return {"error": str(e)}
    
    def get_memory_usage(self) -> Dict:
        """Bellek kullanımını döndür"""
        try:
            if torch.cuda.is_available():
                return {
                    "gpu_memory_allocated": f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB",
                    "gpu_memory_reserved": f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB"
                }
            return {"cpu_mode": True}
        except Exception as e:
            logger.error(f"Memory usage error: {e}")
            return {"error": str(e)}
    
    def clear_memory(self):
        """Belleği temizle"""
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            logger.info("🧹 Bellek temizlendi")
        except Exception as e:
            logger.error(f"Memory clear error: {e}")

# Global chatbot instance
chatbot = None

def get_chatbot():
    """Chatbot instance'ını al"""
    global chatbot
    if chatbot is None:
        try:
            chatbot = HuggingFaceICChatbot('C:\\Users\\Nisa Canbolat\\Desktop\\chatbot_project\\chatbot_project\\data\\veri.json')
        except Exception as e:
            logger.error(f"Chatbot initialization error: {e}")
            # Fallback chatbot
            chatbot = HuggingFaceICChatbot()
    return chatbot

# Flask Routes
@app.route('/health', methods=['GET'])
def health_check():
    """Sistem durumu"""
    try:
        bot = get_chatbot()
        return jsonify({
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "model_info": bot.get_model_info(),
            "data_loaded": bool(bot.data_loader.data),
            "fallback_ready": True
        })
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return jsonify({
            "status": "error",
            "error": str(e)
        }), 500

@app.route('/chat', methods=['POST'])
def chat():
    """Ana chat endpoint"""
    try:
        data = request.get_json()
        
        if not data or 'message' not in data:
            return jsonify({"error": "Mesaj gerekli"}), 400
        
        user_message = data['message'].strip()
        session_id = data.get('session_id')
        
        if not user_message:
            return jsonify({"error": "Boş mesaj"}), 400
        
        # Yanıt üret
        bot = get_chatbot()
        response = bot.generate_response(user_message, session_id)
        
        response["timestamp"] = datetime.now().isoformat()
        response["user_message"] = user_message
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Chat endpoint error: {e}")
        return jsonify({
            "status": "error",
            "bot_response": "Sistem hatası oluştu.",
            "error": str(e)
        }), 500

@app.route('/switch-model', methods=['POST'])
def switch_model():
    """Model değiştir"""
    try:
        data = request.get_json()
        model_name = data.get('model_name')
        
        if not model_name:
            return jsonify({"error": "Model adı gerekli"}), 400
        
        bot = get_chatbot()
        success = bot.switch_model(model_name)
        
        if success:
            return jsonify({
                "status": "success",
                "message": f"Model {model_name} olarak değiştirildi",
                "current_model": bot.current_model
            })
        else:
            return jsonify({"error": "Model değiştirilemedi"}), 400
            
    except Exception as e:
        logger.error(f"Model switch error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/models', methods=['GET'])
def get_models():
    """Mevcut modelleri listele"""
    try:
        bot = get_chatbot()
        return jsonify(bot.get_model_info())
    except Exception as e:
        logger.error(f"Models endpoint error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/clear-memory', methods=['POST'])
def clear_memory():
    """Belleği temizle"""
    try:
        bot = get_chatbot()
        bot.clear_memory()
        return jsonify({
            "status": "success",
            "message": "Bellek temizlendi",
            "memory_info": bot.get_memory_usage()
        })
    except Exception as e:
        logger.error(f"Clear memory error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/reload-data', methods=['POST'])
def reload_data():
    """Veri setini yeniden yükle"""
    try:
        bot = get_chatbot()
        bot.data_loader = ICHoldingDataLoader()
        return jsonify({
            "status": "success",
            "message": "Veri seti başarıyla yeniden yüklendi",
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"Data reload error: {e}")
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

@app.route('/suggestions', methods=['GET'])
def get_suggestions():
    """JSON'dan örnek sorular çek"""
    try:
        bot = get_chatbot()
        faq_data = bot.data_loader.data.get("faq", [])
        
        suggestions = []
        if isinstance(faq_data, list):
            for item in faq_data[:6]:
                if isinstance(item, dict) and "question" in item:
                    question = item["question"]
                    if isinstance(question, str) and question.strip():
                        suggestions.append(question.strip())
        
        if not suggestions:
            suggestions = [
                "IC Holding nedir?",
                "İletişim bilgileriniz nelerdir?",
                "Hangi hizmetleri sunuyorsunuz?",
                "Şirket hakkında bilgi verebilir misiniz?",
                "Hangi sektörlerde faaliyet gösteriyorsunuz?"
            ]
        
        return jsonify({"suggestions": suggestions})
    
    except Exception as e:
        logger.error(f"Suggestions error: {e}")
        return jsonify({
            "suggestions": ["IC Holding hakkında bilgi alabilir miyim?"]
        })

# CORS hatasını önlemek için
@app.route('/session', methods=['OPTIONS'])
def session_options():
    """CORS preflight için"""
    return jsonify({"status": "ok"})

if __name__ == '__main__':
    logger.info("🚀 Hugging Face IC Holding Chatbot başlatılıyor...")
    
    # Gerekli kütüphanelerin yüklenip yüklenmediğini kontrol et
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        logger.info("✅ Gerekli kütüphaneler yüklü")
        
        app.run(debug=True, host='0.0.0.0', port=5000)
        
    except ImportError as e:
        logger.error(f"❌ Gerekli kütüphaneler eksik: {e}")
        logger.error("Lütfen şu komutu çalıştırın: pip install torch transformers accelerate")
        exit(1)