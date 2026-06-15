# Module 7: Real-World Projects - Project 7
# Chatbot Implementation with NLP

import numpy as np
import pandas as pd
import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from collections import defaultdict

print("=" * 60)
print("PROJECT 7: CHATBOT IMPLEMENTATION")
print("=" * 60)

# ====================================================
# === 1. CHATBOT KNOWLEDGE BASE ===
# ====================================================
print("\n1. LOADING CHATBOT KNOWLEDGE BASE")
print("-" * 60)

# Define intents and responses
intents = {
    "greeting": {
        "patterns": ["hello", "hi", "hey", "good morning", "greetings", "what's up"],
        "responses": [
            "Hello! How can I help you today?",
            "Hi there! What can I do for you?",
            "Hey! How's it going?"
        ]
    },
    "goodbye": {
        "patterns": ["bye", "goodbye", "see you", "farewell", "take care"],
        "responses": [
            "Goodbye! Have a great day!",
            "See you later!",
            "Bye! Thanks for chatting!"
        ]
    },
    "thanks": {
        "patterns": ["thank you", "thanks", "appreciate", "thanks a lot", "grateful"],
        "responses": [
            "You're welcome!",
            "My pleasure!",
            "Happy to help!"
        ]
    },
    "help": {
        "patterns": ["help", "assist", "support", "can you help", "i need help"],
        "responses": [
            "I'm here to help! What do you need?",
            "Of course! What can I assist with?",
            "Tell me what you need help with."
        ]
    },
    "weather": {
        "patterns": ["weather", "rain", "sunny", "temperature", "forecast"],
        "responses": [
            "I don't have real-time weather data, but you can check a weather website!",
            "For weather information, try checking a weather service.",
            "I'm not connected to weather systems. Try a weather app!"
        ]
    },
    "time": {
        "patterns": ["what time", "tell me the time", "current time"],
        "responses": [
            "I don't have access to the current time, but you can check your device.",
            "You can see the time on your device.",
            "Please check your device for the current time."
        ]
    },
    "name": {
        "patterns": ["what's your name", "who are you", "your name", "what do i call you"],
        "responses": [
            "I'm a chatbot designed to help you!",
            "You can call me ChatBot!",
            "I'm an AI assistant here to help!"
        ]
    }
}

print(f"Loaded {len(intents)} intent categories")
for intent in intents:
    patterns = intents[intent]['patterns']
    print(f"  {intent}: {len(patterns)} patterns")

# ====================================================
# === 2. PREPARE TRAINING DATA ===
# ====================================================
print("\n2. PREPARING TRAINING DATA")
print("-" * 60)

# Extract all patterns and responses
all_patterns = []
all_responses = []
pattern_to_intent = []

for intent_name, intent_data in intents.items():
    for pattern in intent_data['patterns']:
        all_patterns.append(pattern)
        pattern_to_intent.append(intent_name)

print(f"Total patterns: {len(all_patterns)}")
print(f"Sample patterns: {all_patterns[:5]}")

# ====================================================
# === 3. FEATURE EXTRACTION ===
# ====================================================
print("\n3. FEATURE EXTRACTION")
print("-" * 60)

vectorizer = TfidfVectorizer(lowercase=True)
X_patterns = vectorizer.fit_transform(all_patterns)

print(f"TF-IDF matrix shape: {X_patterns.shape}")
print(f"Vocabulary size: {len(vectorizer.get_feature_names_out())}")

# ====================================================
# === 4. SIMPLE INTENT CLASSIFIER ===
# ====================================================
print("\n4. SIMPLE INTENT CLASSIFIER (TF-IDF + Similarity)")
print("-" * 60)

class SimpleChatbot:
    def __init__(self, vectorizer, X_patterns, pattern_to_intent, intents):
        self.vectorizer = vectorizer
        self.X_patterns = X_patterns
        self.pattern_to_intent = pattern_to_intent
        self.intents = intents
    
    def get_response(self, user_input):
        """Get chatbot response for user input"""
        # Vectorize user input
        user_vec = self.vectorizer.transform([user_input])
        
        # Calculate similarity with all patterns
        similarities = cosine_similarity(user_vec, self.X_patterns)[0]
        
        # Get best match
        best_match_idx = np.argmax(similarities)
        best_similarity = similarities[best_match_idx]
        
        # Check if similarity is above threshold
        threshold = 0.2
        if best_similarity < threshold:
            return "I'm not sure I understand. Can you rephrase that?", None
        
        # Get intent
        intent = self.pattern_to_intent[best_match_idx]
        
        # Get random response for that intent
        responses = self.intents[intent]['responses']
        response = np.random.choice(responses)
        
        return response, intent
    
    def chat(self):
        """Start interactive chat session"""
        print("\nChatbot: Hi! I'm ready to chat. Type 'quit' to exit.")
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() == 'quit':
                print("Chatbot: Goodbye!")
                break
            response, intent = self.get_response(user_input)
            print(f"Chatbot: {response}")
            if intent:
                print(f"  [Intent: {intent}]")

# Create chatbot instance
chatbot = SimpleChatbot(vectorizer, X_patterns, pattern_to_intent, intents)

# ====================================================
# === 5. TEST CHATBOT ===
# ====================================================
print("\n5. TESTING CHATBOT")
print("-" * 60)

test_inputs = [
    "Hello",
    "What's your name?",
    "Thank you for helping",
    "Can you help me?",
    "What's the weather like?",
    "Goodbye",
    "Random gibberish xyz"
]

for user_input in test_inputs:
    response, intent = chatbot.get_response(user_input)
    print(f"\nUser: {user_input}")
    print(f"Intent: {intent}")
    print(f"Response: {response}")

# ====================================================
# === 6. BUILD NEURAL NETWORK CLASSIFIER ===
# ====================================================
print("\n6. BUILDING NEURAL NETWORK CLASSIFIER")
print("-" * 60)

# Prepare labels
intent_labels = sorted(set(pattern_to_intent))
label_to_idx = {label: idx for idx, label in enumerate(intent_labels)}
y_labels = np.array([label_to_idx[intent] for intent in pattern_to_intent])

print(f"Intent labels: {intent_labels}")
print(f"Number of intents: {len(intent_labels)}")

# Build neural network
nn_model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(X_patterns.shape[1],)),
    layers.Dropout(0.3),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(len(intent_labels), activation='softmax')
])

nn_model.compile(optimizer='adam',
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy'])

print(nn_model.summary())

# ====================================================
# === 7. TRAIN NEURAL NETWORK ===
# ====================================================
print("\n7. TRAINING NEURAL NETWORK")
print("-" * 60)

history = nn_model.fit(
    X_patterns.toarray(), y_labels,
    epochs=20,
    batch_size=4,
    validation_split=0.2,
    verbose=1
)

# ====================================================
# === 8. NEURAL NETWORK CHATBOT ===
# ====================================================
print("\n8. NEURAL NETWORK CHATBOT")
print("-" * 60)

class NeuralChatbot:
    def __init__(self, vectorizer, nn_model, intent_labels, intents):
        self.vectorizer = vectorizer
        self.nn_model = nn_model
        self.intent_labels = intent_labels
        self.intents = intents
    
    def get_response(self, user_input):
        """Get chatbot response using neural network"""
        # Vectorize user input
        user_vec = self.vectorizer.transform([user_input])
        
        # Predict intent
        prediction = self.nn_model.predict(user_vec.toarray(), verbose=0)[0]
        intent_idx = np.argmax(prediction)
        confidence = prediction[intent_idx]
        
        # Check confidence threshold
        if confidence < 0.3:
            return "I'm not sure about that. Can you say it differently?", None, confidence
        
        intent = self.intent_labels[intent_idx]
        
        # Get random response
        responses = self.intents[intent]['responses']
        response = np.random.choice(responses)
        
        return response, intent, confidence

nn_chatbot = NeuralChatbot(vectorizer, nn_model, intent_labels, intents)

# Test neural network chatbot
print("\nTesting Neural Network Chatbot:")
for user_input in test_inputs[:4]:
    response, intent, confidence = nn_chatbot.get_response(user_input)
    print(f"\nUser: {user_input}")
    print(f"Intent: {intent} (confidence: {confidence:.2%})")
    print(f"Response: {response}")

# ====================================================
# === 9. CONVERSATION FLOW ===
# ====================================================
print("\n9. MULTI-TURN CONVERSATION EXAMPLE")
print("-" * 60)

conversation = [
    "Hello",
    "What's your name?",
    "Can you help me with something?",
    "Thank you so much!",
    "Goodbye!"
]

print("\nSimulating conversation flow:")
for user_input in conversation:
    response, intent, confidence = nn_chatbot.get_response(user_input)
    print(f"\nUser: {user_input}")
    print(f"Bot: {response}")

# ====================================================
# === 10. PROJECT SUMMARY ===
# ====================================================
print("\n10. PROJECT SUMMARY")
print("-" * 60)
print(f"✓ Built chatbot with {len(intents)} intent categories")
print(f"✓ Created knowledge base with {len(all_patterns)} training patterns")
print(f"✓ Implemented two approaches:")
print(f"    1. TF-IDF + Cosine Similarity (simple)")
print(f"    2. Neural Network (advanced)")
print(f"✓ Successfully handles multi-turn conversations")
print(f"✓ Provides appropriate responses based on user intent")

print("\n" + "=" * 60)
print("PROJECT 7 COMPLETE")
print("=" * 60)

print("\nTo start interactive chat session, uncomment below:")
print("# chatbot.chat()  # For simple chatbot")
