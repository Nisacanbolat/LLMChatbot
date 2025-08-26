# chatbot.py

from chatterbot import ChatBot
from chatterbot.trainers import ChatterBotCorpusTrainer

class ChatBotHandler:
    def __init__(self):
        # ChatBot nesnesini oluşturma
        self.chatbot = ChatBot(
            'CompanyBot', 
            logic_adapters=['chatterbot.logic.BestMatch']
        )
        
        # ChatBot'u eğitme
        self.train_chatbot()

    def train_chatbot(self):
        # Eğitim verisi olarak Türkçe veritabanı kullanma
        trainer = ChatterBotCorpusTrainer(self.chatbot)
        trainer.train('chatterbot.corpus.turkish')  # Türkçe veritabanı

    def get_response(self, user_input):
        # Kullanıcıdan alınan mesaja yanıt döndürme
        return self.chatbot.get_response(user_input)
