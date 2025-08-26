# main.py - IC Holding Chatbot Backend
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    AutoModelForQuestionAnswering,
    pipeline
)
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import json
from datetime import datetime
import logging

app = Flask(__name__)
CORS(app)

# Logging yapılandırması
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ICHoldingChatbot:
    def __init__(self):
        logger.info("Chatbot başlatılıyor...")
        
        # Hugging Face modellerini yükle
        self.load_models()
        
        # IC Holding bilgi bankasını oluştur
        self.create_knowledge_base()
        
        # TF-IDF vektorizasyonu için
        self.vectorizer = TfidfVectorizer(
            stop_words=self.get_turkish_stopwords(),
            ngram_range=(1, 2),
            max_features=5000
        )
        self.fit_vectorizer()
        
        logger.info("Chatbot hazır!")
    
    def load_models(self):
        """Hugging Face modellerini yükle"""
        try:
            # Türkçe sentiment analysis modeli
            self.sentiment_model = pipeline(
                "sentiment-analysis",
                model="savasy/bert-base-turkish-sentiment-cased",
                tokenizer="savasy/bert-base-turkish-sentiment-cased"
            )
            
            # Türkçe BERT modeli - soru cevaplama için
            self.qa_tokenizer = AutoTokenizer.from_pretrained(
                "dbmdz/bert-base-turkish-cased"
            )
            self.qa_model = AutoModelForSequenceClassification.from_pretrained(
                "dbmdz/bert-base-turkish-cased",
                num_labels=len(self.get_intent_labels())
            )
            
            # Text generation için
            self.text_generator = pipeline(
                "text-generation",
                model="microsoft/DialoGPT-medium",
                tokenizer="microsoft/DialoGPT-medium"
            )
            
            logger.info("Modeller başarıyla yüklendi")
            
        except Exception as e:
            logger.error(f"Model yükleme hatası: {e}")
            # Fallback modelleri kullan
            self.load_fallback_models()
    
    def load_fallback_models(self):
        """Basit fallback modelleri"""
        self.sentiment_model = None
        self.qa_model = None
        self.text_generator = None
        logger.warning("Fallback modelleri kullanılıyor")
    
    def create_knowledge_base(self):
        """IC Holding bilgi bankası"""
        self.knowledge_base = {
            "company_info": [
                {
                    "question": "IC Holding nedir",
                    "answer": "IC Holding, 1973 yılında kurulan, Türkiye'nin önde gelen çok sektörlü holding şirketlerinden biridir. Gıda, inşaat, enerji ve teknoloji sektörlerinde faaliyet göstermektedir.",
                    "keywords": ["ic holding", "şirket", "hakkında", "nedir", "kuruluş", "tarih"],
                    "intent": "company_info"
                },
                {
                    "question": "IC Holding'in misyon ve vizyonu nedir",
                    "answer": "Misyonumuz: Kaliteli ürün ve hizmetlerle müşteri memnuniyetini en üst düzeyde tutmak. Vizyonumuz: Sürdürülebilir büyüme ile sektöründe lider konuma gelmek.",
                    "keywords": ["misyon", "vizyon", "amaç", "hedef"],
                    "intent": "company_info"
                }
            ],
            "services": [
                {
                    "question": "IC Holding hangi sektörlerde faaliyet gösteriyor",
                    "answer": "Ana faaliyet alanlarımız: 1) Gıda İmalatı ve Dağıtımı 2) İnşaat ve Emlak Geliştirme 3) Yenilenebilir Enerji Projeleri 4) Bilişim Teknolojileri ve Dijital Çözümler",
                    "keywords": ["hizmet", "sektör", "faaliyet", "alan", "neler yapıyor"],
                    "intent": "services"
                },
                {
                    "question": "Gıda ürünleri nelerdir",
                    "answer": "Gıda sektöründe kaliteli ürünler üretiyoruz: Un ve unlu mamuller, süt ürünleri, et ürünleri, hazır gıdalar ve organik ürün serileri.",
                    "keywords": ["gıda", "ürün", "üretim", "kalite", "marka"],
                    "intent": "products"
                }
            ],
            "contact": [
                {
                    "question": "IC Holding iletişim bilgileri",
                    "answer": "📍 Adres: Maslak Mahallesi, Büyükdere Cad. No:123, Sarıyer/İstanbul\n📞 Telefon: +90 212 123 45 67\n✉️ E-posta: info@icholding.com.tr\n🌐 Web: www.icholding.com.tr",
                    "keywords": ["iletişim", "adres", "telefon", "email", "ulaşım"],
                    "intent": "contact"
                }
            ],
            "career": [
                {
                    "question": "IC Holding kariyer fırsatları",
                    "answer": "Dinamik ve genç ekibimize katılmak için açık pozisyonlarımızı inceleyebilirsiniz. HR departmanı: kariyer@icholding.com.tr",
                    "keywords": ["kariyer", "iş", "çalışmak", "pozisyon", "başvuru"],
                    "intent": "career"
                }
            ]
        }
    
    def get_intent_labels(self):
        """Intent etiketleri"""
        return ["company_info", "services", "products", "contact", "career", "general"]
    
    def get_turkish_stopwords(self):
        """Türkçe stop words"""
        return [
            "bir", "bu", "şu", "o", "de", "da", "ki", "ile", "için", "ve", "veya", 
            "ama", "fakat", "çok", "daha", "en", "kadar", "gibi", "nasıl", "ne", 
            "neden", "niye", "niçin", "hangi", "hangisi", "kim", "kimi"
        ]
    
    def fit_vectorizer(self):
        """TF-IDF vektorizasyonu için tüm metinleri hazırla"""
        all_texts = []
        
        for category in self.knowledge_base.values():
            for item in category:
                all_texts.append(item["question"])
                all_texts.append(item["answer"])
                all_texts.extend(item["keywords"])
        
        self.vectorizer.fit(all_texts)
        
        # Her bir bilgi parçası için vektör oluştur
        self.knowledge_vectors = {}
        for category_name, category_items in self.knowledge_base.items():
            self.knowledge_vectors[category_name] = []
            for item in category_items:
                text = f"{item['question']} {' '.join(item['keywords'])} {item['answer']}"
                vector = self.vectorizer.transform([text])
                self.knowledge_vectors[category_name].append({
                    'vector': vector,
                    'item': item
                })
    
    def preprocess_text(self, text):
        """Metin ön işleme"""
        # Türkçe karakterleri koru
        text = text.lower()
        # Gereksiz boşlukları temizle
        text = re.sub(r'\s+', ' ', text)
        # Özel karakterleri temizle (Türkçe karakterler hariç)
        text = re.sub(r'[^\w\sçğıöşüÇĞIÖŞÜ]', '', text)
        return text.strip()
    
    def analyze_sentiment(self, text):
        """Sentiment analizi"""
        try:
            if self.sentiment_model:
                result = self.sentiment_model(text)
                return {
                    'label': result[0]['label'],
                    'score': result[0]['score']
                }
        except Exception as e:
            logger.error(f"Sentiment analizi hatası: {e}")
        
        # Basit kural tabanlı sentiment
        positive_words = ['teşekkür', 'güzel', 'harika', 'mükemmel', 'beğendim', 'başarılı', 'iyi']
        negative_words = ['kötü', 'berbat', 'sorun', 'problem', 'şikayet', 'memnun değil']
        
        words = text.lower().split()
        pos_count = sum(1 for word in words if word in positive_words)
        neg_count = sum(1 for word in words if word in negative_words)
        
        if pos_count > neg_count:
            return {'label': 'POSITIVE', 'score': 0.7}
        elif neg_count > pos_count:
            return {'label': 'NEGATIVE', 'score': 0.7}
        else:
            return {'label': 'NEUTRAL', 'score': 0.5}
    
    def find_best_match(self, user_question):
        """En iyi eşleşmeyi bul"""
        user_vector = self.vectorizer.transform([self.preprocess_text(user_question)])
        
        best_match = None
        max_similarity = 0
        
        for category_name, items in self.knowledge_vectors.items():
            for item_data in items:
                similarity = cosine_similarity(user_vector, item_data['vector'])[0][0]
                
                if similarity > max_similarity:
                    max_similarity = similarity
                    best_match = {
                        'item': item_data['item'],
                        'similarity': similarity,
                        'category': category_name
                    }
        
        return best_match if max_similarity > 0.3 else None
    
    def generate_response(self, user_message):
        """Ana yanıt üretme fonksiyonu"""
        try:
            # Metin ön işleme
            processed_message = self.preprocess_text(user_message)
            
            # Sentiment analizi
            sentiment = self.analyze_sentiment(user_message)
            
            # En iyi eşleşmeyi bul
            match = self.find_best_match(processed_message)
            
            if match:
                response = match['item']['answer']
                
                # Sentiment'a göre yanıtı uyarla
                if sentiment['label'] == 'POSITIVE':
                    response = f"Memnun oldum! 😊 {response}"
                elif sentiment['label'] == 'NEGATIVE':
                    response = f"Anlıyorum, size daha iyi yardımcı olmaya çalışacağım. {response}"
                
                return {
                    'response': response,
                    'confidence': match['similarity'],
                    'intent': match['item']['intent'],
                    'category': match['category'],
                    'sentiment': sentiment
                }
            else:
                # Fallback yanıtlar
                fallback_responses = [
                    "Bu konuda size nasıl yardımcı olabilirim? Daha spesifik bir soru sorabilir misiniz?",
                    "Lütfen sorunuzu daha detaylı açıklayabilir misiniz? Size daha iyi yardımcı olmak isterim.",
                    "İlginiz için teşekkürler. Bu konu hakkında daha fazla bilgi için müşteri hizmetlerimizle iletişime geçebilirsiniz."
                ]
                
                import random
                response = random.choice(fallback_responses)
                
                return {
                    'response': response,
                    'confidence': 0.1,
                    'intent': 'unknown',
                    'category': 'fallback',
                    'sentiment': sentiment
                }
                
        except Exception as e:
            logger.error(f"Yanıt üretme hatası: {e}")
            return {
                'response': "Üzgünüm, bir hata oluştu. Lütfen tekrar deneyin.",
                'confidence': 0.0,
                'intent': 'error',
                'category': 'error',
                'sentiment': {'label': 'NEUTRAL', 'score': 0.5}
            }

# Global chatbot instance
chatbot = ICHoldingChatbot()

@app.route('/api/chat', methods=['POST'])
def chat():
    """Chat endpoint"""
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        
        if not user_message:
            return jsonify({'error': 'Mesaj boş olamaz'}), 400
        
        # Yanıt üret
        result = chatbot.generate_response(user_message)
        
        # Response formatı
        response = {
            'message': result['response'],
            'confidence': round(result['confidence'], 2),
            'intent': result['intent'],
            'category': result['category'],
            'sentiment': result['sentiment'],
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Chat endpoint hatası: {e}")
        return jsonify({'error': 'Sunucu hatası'}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Sağlık kontrolü"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': {
            'sentiment': chatbot.sentiment_model is not None,
            'qa': chatbot.qa_model is not None,
            'generator': chatbot.text_generator is not None
        }
    })

@app.route('/api/stats', methods=['GET'])
def stats():
    """İstatistikler"""
    return jsonify({
        'knowledge_base_size': sum(len(items) for items in chatbot.knowledge_base.values()),
        'categories': list(chatbot.knowledge_base.keys()),
        'intents': chatbot.get_intent_labels()
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)