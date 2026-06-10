import streamlit as st
st.set_page_config(
    page_title="Advanced AI News Analysis System",
    layout="wide",
    initial_sidebar_state="expanded"
)

import torch
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,pipeline)
import google.generativeai as genai
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import faiss
import re
from textblob import TextBlob
from collections import Counter, defaultdict
import hashlib
import json
import time
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

VW_AVAILABLE = False

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

try:
    import feedparser
    FEEDPARSER_AVAILABLE = True
except ImportError:
    FEEDPARSER_AVAILABLE = False

from sklearn.feature_extraction.text import TfidfVectorizer
import sqlite3
class Config:
    NEWS_API_KEY = GROQ_API_KEY = os.getenv("NewsAPI_KEY")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY") 
    GEMINI_API_KEY = GROQ_API_KEY = os.getenv("Gemini_API_KEY")
    FAKE_NEWS_MODEL_PATH = "Finetuning"
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    CACHE_DURATION = 300 
    MAX_ARTICLES_PER_QUERY = 20
    
    FACT_CHECK_SOURCES = {
        'snopes': 'https://www.snopes.com/feed/',
        'politifact': 'https://www.politifact.com/rss/statements/',
        'factcheck': 'https://www.factcheck.org/feed/'
    }
    
    POLITICAL_KEYWORDS = {
        'left': ['progressive', 'liberal', 'democrat', 'climate change', 'social justice', 
                'equality', 'regulation', 'welfare', 'universal healthcare', 'gun control',
                'diversity', 'inclusion', 'renewable energy', 'labor unions'],
        'right': ['conservative', 'republican', 'traditional', 'free market', 
                 'immigration control', 'second amendment', 'deregulation', 'tax cuts',
                 'law and order', 'traditional values', 'national security', 'border security'],
        'neutral': ['bipartisan', 'moderate', 'centrist', 'balanced', 'objective',
                   'nonpartisan', 'factual', 'data-driven', 'evidence-based']
    }

class TriPerspectiveSummarizer:
    def __init__(self, gemini_api_key: str):
        self.gemini_api_key = gemini_api_key
        self.political_keywords = Config.POLITICAL_KEYWORDS
        self._configure_gemini()
        
    def _configure_gemini(self):
        if not self.gemini_api_key or self.gemini_api_key == "YOUR_GEMINI_API_KEY":
            st.warning("Gemini API key not found. AI summaries will use a basic fallback.")
            self.model = None
            return False
        try:
            genai.configure(api_key=self.gemini_api_key)
            self.model = genai.GenerativeModel('gemini-2.5-flash-preview-04-17')
            return True
        except Exception as e:
            st.error(f"Failed to configure Gemini: {e}")
            self.model = None
            return False

    @st.cache_data(ttl=3600)
    def generate_tri_perspective_summaries(_self, article_content: str, title: str) -> Dict[str, str]:
        if not _self.model:
            full_text = f"Title: {title}\n\nContent: {article_content[:2000]}"
            return {
                'left': _self._intelligent_fallback_summary(f"progressive perspective. Article: {full_text}", full_text),
                'right': _self._intelligent_fallback_summary(f"conservative perspective. Article: {full_text}", full_text),
                'neutral': _self._intelligent_fallback_summary(f"neutral perspective. Article: {full_text}", full_text),
            }

        full_text = f"Title: {title}\n\nContent: {article_content[:2000]}"
        perspectives = {
            'left': _self._make_gemini_request(_self._generate_left_summary_prompt(full_text)),
            'right': _self._make_gemini_request(_self._generate_right_summary_prompt(full_text)),
            'neutral': _self._make_gemini_request(_self._generate_neutral_summary_prompt(full_text)),
        }
        return perspectives
    
    def _make_gemini_request(self, prompt: str) -> str:
        if not self.model:
            return self._intelligent_fallback_summary(prompt, prompt)

        try:
            response = self.model.generate_content(prompt)
            time.sleep(1.1)
            return response.text.strip()
        except Exception as e:
            st.warning(f"Gemini API Error: {e}")
            return self._intelligent_fallback_summary(prompt, prompt) 
        
    def _intelligent_fallback_summary(self, prompt: str, content: str) -> str:
        if not content or "Article:" not in content:
            return self._simple_fallback_summary(prompt)
        sentences = content.replace("Article:", "").strip().split('.')
        if not sentences:
             return self._simple_fallback_summary(prompt)
        if "progressive" in prompt.lower() or "liberal" in prompt.lower():
            return self._extract_biased_sentences(sentences, 'left')
        elif "conservative" in prompt.lower() or "traditional" in prompt.lower():
            return self._extract_biased_sentences(sentences, 'right')
        else:
            return self._extract_neutral_sentences(sentences)

    def _generate_left_summary_prompt(self, content: str) -> str:
        return f"""
        Analyze the following news article from a detailed progressive/left-leaning perspective. Your analysis should be comprehensive (around 250 words) and explore themes like social justice, systemic inequality, worker rights, environmental impact, or the role of government. Provide a nuanced viewpoint.

        Article:
        {content}
        """

    def _generate_right_summary_prompt(self, content: str) -> str:
        return f"""
        Analyze the following news article from a detailed conservative/right-leaning perspective. Your analysis should be comprehensive (around 250 words) and explore themes like individual liberty, free markets, limited government, traditional values, or national security. Provide a nuanced viewpoint.

        Article:
        {content}
        """

    def _generate_neutral_summary_prompt(self, content: str) -> str:
        return f"""
        Provide a detailed, neutral, and objective summary of the following news article. Your summary should be comprehensive (around 250 words) and stick strictly to verifiable facts presented in the text. Avoid any form of interpretation, bias, or emotional language.

        Article:
        {content}
        """
        
    def _extract_biased_sentences(self, sentences: list, bias: str) -> str:
        keywords = self.political_keywords.get(bias, [])
        sentence_scores = []
        for sentence in sentences[:10]:
            sentence_lower = sentence.lower()
            score = sum(1 for keyword in keywords if keyword in sentence_lower)
            if score > 0 and len(sentence.strip()) > 20:
                sentence_scores.append((sentence.strip(), score))
        sentence_scores.sort(key=lambda x: x[1], reverse=True)
        top_sentences = [s[0] for s in sentence_scores[:2]]
        if top_sentences:
            return '. '.join(top_sentences) + '.'
        else:
            return self._simple_fallback_summary(f"{bias} perspective")
    
    def _extract_neutral_sentences(self, sentences: list) -> str:
        factual_indicators = ['according to', 'data shows', 'study', 'research', 'reported']
        neutral_sentences = []
        for sentence in sentences[:10]:
            sentence_lower = sentence.lower()
            has_factual = any(indicator in sentence_lower for indicator in factual_indicators)
            bias_count = sum(1 for bias_words in self.political_keywords.values() for word in bias_words if word in sentence_lower)
            if (has_factual or bias_count == 0) and len(sentence.strip()) > 20:
                neutral_sentences.append(sentence.strip())
        if neutral_sentences:
            return '. '.join(neutral_sentences[:2]) + '.'
        else:
            return "This article presents factual information about current events and their implications."

    def _simple_fallback_summary(self, prompt: str) -> str:
        if "progressive" in prompt.lower():
            return "This article highlights important social and economic justice issues that require progressive policy solutions."
        elif "conservative" in prompt.lower():
            return "This article demonstrates the importance of traditional values and free-market principles in addressing current challenges."
        else:
            return "This article presents factual information about current events and their implications."
        
class TrendPredictor:
    def __init__(self):
        self.trend_data = defaultdict(list)
        self.db_path = "trend_data.db"
        self._init_database()
    
    def _init_database(self):
        """Initialize SQLite database for trend tracking"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS trend_data (
                topic TEXT,
                date TEXT,
                article_count INTEGER,
                timestamp REAL
            )
        ''')
        conn.commit()
        conn.close()
    
    def record_topic_activity(self, topic: str, article_count: int):
        """Record daily activity for a topic"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        today = datetime.now().strftime('%Y-%m-%d')
        timestamp = time.time()
        
        # Insert or update today's count
        cursor.execute('''
            INSERT OR REPLACE INTO trend_data (topic, date, article_count, timestamp)
            VALUES (?, ?, ?, ?)
        ''', (topic, today, article_count, timestamp))
        
        conn.commit()
        conn.close()
    
    def predict_trend(self, topic: str) -> str:
        """Predict trend direction using Prophet or simple heuristics"""
        try:
            conn = sqlite3.connect(self.db_path)
            df = pd.read_sql_query('''
                SELECT date, article_count FROM trend_data 
                WHERE topic = ? 
                ORDER BY date DESC 
                LIMIT 14
            ''', conn, params=(topic,))
            conn.close()
            
            if len(df) < 3:
                return "→"  # Not enough data
            
            if PROPHET_AVAILABLE:
                df['ds'] = pd.to_datetime(df['date'])
                df['y'] = df['article_count']
                df = df[['ds', 'y']]
                
                # Fit Prophet model
                model = Prophet(daily_seasonality=False, weekly_seasonality=False, yearly_seasonality=False)
                model.fit(df)
                
                # Make future predictions
                future = model.make_future_dataframe(periods=2)
                forecast = model.predict(future)
                
                # Analyze trend
                recent_values = forecast['yhat'].tail(3).values
                if len(recent_values) >= 2:
                    trend_slope = recent_values[-1] - recent_values[-2]
                    if trend_slope > 0.1:
                        return "↑"
                    elif trend_slope < -0.1:
                        return "↓"
                    else:
                        return "→"
            else:
                recent_counts = df['article_count'].values
                if len(recent_counts) >= 3:
                    recent_avg = np.mean(recent_counts[:3])
                    older_avg = np.mean(recent_counts[3:]) if len(recent_counts) > 3 else recent_avg
                    
                    if recent_avg > older_avg * 1.2:
                        return "↑"
                    elif recent_avg < older_avg * 0.8:
                        return "↓"
                    else:
                        return "→"
            
            return "→"
            
        except Exception as e:
            st.warning(f"Trend prediction error: {e}")
            return "→"
    
    def get_trend_analysis(self, topics: List[str], article_counts: Dict[str, int]) -> Dict[str, str]:
        trends = {}
        
        for topic in topics:
            if topic in article_counts:
                self.record_topic_activity(topic, article_counts[topic])
            trends[topic] = self.predict_trend(topic)
        
        return trends

class ClaimVerifier:
    def __init__(self):
        if SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                st.warning("spaCy model not found. Using simple claim extraction.")
                self.nlp = None
        else:
            self.nlp = None
        
        self.fact_check_cache = {}
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        self._load_fact_check_data()
    
    def _load_fact_check_data(self):
        self.fact_checks = []
        
        if not FEEDPARSER_AVAILABLE:
            self.fact_checks = [
                {
                    'title': 'False claim about vaccine safety',
                    'summary': 'This claim has been debunked by multiple studies',
                    'link': 'https://example.com',
                    'source': 'mock',
                    'published': '2024-01-01'
                }
            ]
            return
        
        for source, url in Config.FACT_CHECK_SOURCES.items():
            try:
                feed = feedparser.parse(url)
                for entry in feed.entries[:50]:  # Limit to recent entries
                    self.fact_checks.append({
                        'title': entry.title,
                        'summary': entry.get('summary', ''),
                        'link': entry.link,
                        'source': source,
                        'published': entry.get('published', '')
                    })
            except Exception as e:
                st.warning(f"Error loading {source} fact-checks: {e}")
    
    def extract_claims(self, text: str) -> List[str]:
        """Extract factual claims from text"""
        if self.nlp:
            return self._spacy_claim_extraction(text)
        else:
            return self._simple_claim_extraction(text)
    
    def _spacy_claim_extraction(self, text: str) -> List[str]:
        """Extract claims using spaCy"""
        doc = self.nlp(text)
        claims = []
        
        # Extract sentences with factual indicators
        factual_indicators = ['according to', 'study shows', 'research indicates', 
                             'data reveals', 'statistics show', 'report states']
        
        for sent in doc.sents:
            sent_text = sent.text.strip()
            if any(indicator in sent_text.lower() for indicator in factual_indicators):
                claims.append(sent_text)
            elif any(ent.label_ in ['PERCENT', 'MONEY', 'QUANTITY', 'DATE'] for ent in sent.ents):
                claims.append(sent_text)
        
        return claims[:5]  # Limit to top 5 claims
    
    def _simple_claim_extraction(self, text: str) -> List[str]:
        """Fallback claim extraction without spaCy"""
        sentences = text.split('.')
        claims = []
        
        claim_patterns = [
            r'\d+%', r'\$\d+', r'\d+ million', r'\d+ billion',
            r'study', r'research', r'report', r'according to'
        ]
        
        for sentence in sentences:
            if any(re.search(pattern, sentence.lower()) for pattern in claim_patterns):
                claims.append(sentence.strip())
        
        return claims[:5]
    
    def verify_claims(self, claims: List[str]) -> Dict[str, str]:
        """Verify claims against fact-check database"""
        verification_results = {}
        
        if not self.fact_checks:
            return {claim: "UNVERIFIED" for claim in claims}
        
        # Create corpus for similarity matching
        fact_check_texts = [fc['title'] + ' ' + fc['summary'] for fc in self.fact_checks]
        
        try:
            # Fit vectorizer on fact-check corpus
            fact_check_vectors = self.vectorizer.fit_transform(fact_check_texts)
            
            for claim in claims:
                claim_vector = self.vectorizer.transform([claim])
                similarities = (fact_check_vectors * claim_vector.T).toarray().flatten()
                
                max_similarity_idx = np.argmax(similarities)
                max_similarity = similarities[max_similarity_idx]
                
                if max_similarity > 0.3:  # Threshold for similarity
                    fact_check = self.fact_checks[max_similarity_idx]
                    
                    # Simple verification based on source and content
                    if 'false' in fact_check['title'].lower() or 'debunked' in fact_check['summary'].lower():
                        verification_results[claim] = "DISPUTED"
                    elif 'true' in fact_check['title'].lower() or 'confirmed' in fact_check['summary'].lower():
                        verification_results[claim] = "VERIFIED"
                    else:
                        verification_results[claim] = "MIXED"
                else:
                    verification_results[claim] = "UNVERIFIED"
                    
        except Exception as e:
            st.warning(f"Claim verification error: {e}")
            verification_results = {claim: "UNVERIFIED" for claim in claims}
        
        return verification_results

class DiversityController:
    def __init__(self):
        self.db_path = "user_profiles.db"
        self._init_database()
        if VW_AVAILABLE:
            self._init_vw_model()
        else:
            self.vw_model = None
    
    def _init_database(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                bias_preferences TEXT,
                total_interactions INTEGER,
                last_updated REAL
            )
        ''')
        conn.commit()
        conn.close()
            
    def get_user_stats(self, user_id: str) -> Dict:
        profile = self._load_user_profile(user_id)
    
        total_interactions = profile['total_interactions']
        bias_preferences = profile['bias_preferences']
    
        if total_interactions == 0:
            return {'status': 'new_user', 'dominant_bias': 'neutral', 'total_interactions': 0}
    
        dominant_bias = max(bias_preferences.keys(), key=lambda k: bias_preferences[k]) if bias_preferences else 'neutral'
    
        return {
        'status': 'active_user',
        'dominant_bias': dominant_bias,
        'total_interactions': total_interactions,
        'bias_distribution': bias_preferences
        }
    
    def _load_user_profile(self, user_id: str) -> Dict:
        """Load user profile from database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT bias_preferences, total_interactions FROM user_profiles 
            WHERE user_id = ?
        ''', (user_id,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            bias_preferences = json.loads(result[0]) if result[0] else {}
            return {
                'bias_preferences': bias_preferences,
                'total_interactions': result[1] or 0
            }
        else:
            return {
                'bias_preferences': {},
                'total_interactions': 0
            }
    
    def _save_user_profile(self, user_id: str, profile: Dict):
        """Save user profile to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        bias_preferences_json = json.dumps(profile['bias_preferences'])
        
        cursor.execute('''
            INSERT OR REPLACE INTO user_profiles 
            (user_id, bias_preferences, total_interactions, last_updated)
            VALUES (?, ?, ?, ?)
        ''', (user_id, bias_preferences_json, profile['total_interactions'], time.time()))
        
        conn.commit()
        conn.close()
    
    def track_user_interaction(self, user_id: str, article_bias: str, interaction_type: str, duration: float = 0):
        """Track user interactions for profiling with persistence"""
        profile = self._load_user_profile(user_id)
        
        # Update bias preferences
        if interaction_type == 'click':
            profile['bias_preferences'][article_bias] = profile['bias_preferences'].get(article_bias, 0) + 1
        elif interaction_type == 'long_read':
            profile['bias_preferences'][article_bias] = profile['bias_preferences'].get(article_bias, 0) + 2
        elif interaction_type == 'view':
            profile['bias_preferences'][article_bias] = profile['bias_preferences'].get(article_bias, 0) + 0.1
        
        profile['total_interactions'] += 1
        
        # Save back to database
        self._save_user_profile(user_id, profile)
    
    def get_user_bias_preference(self, user_id: str) -> str:
        """Get user's dominant bias preference"""
        profile = self._load_user_profile(user_id)
        preferences = profile['bias_preferences']
        
        if not preferences:
            return 'neutral'
        
        return max(preferences.keys(), key=lambda k: preferences[k])
    
    def apply_diversity_filter(self, articles: List[Dict], user_id: str, diversity_level: float) -> List[Dict]:
        if not articles:
            return articles
        
        user_preference = self.get_user_bias_preference(user_id)
        preferred_articles = []
        other_articles = []
        
        for article in articles:
            article_bias = article.get('political_bias', {}).get('dominant', 'neutral').lower()
            if article_bias == user_preference.lower():
                preferred_articles.append(article)
            else:
                other_articles.append(article)
        
        total_articles = len(articles)
        preferred_count = int(total_articles * (1 - diversity_level))
        diverse_count = total_articles - preferred_count
        selected_preferred = preferred_articles[:preferred_count] if preferred_articles else []
        selected_diverse = other_articles[:diverse_count] if other_articles else []
        for article in selected_diverse:
            article['is_diverse_pick'] = True
            article['diverse_reason'] = f"Included to show {article.get('political_bias', {}).get('dominant', 'different')} perspective"
        
        for article in selected_preferred:
            article['is_diverse_pick'] = False
        
        if len(selected_preferred) < preferred_count:
            remaining = preferred_count - len(selected_preferred)
            additional_diverse = other_articles[diverse_count:diverse_count + remaining]
            for article in additional_diverse:
                article['is_diverse_pick'] = True
                article['diverse_reason'] = "Included due to limited preferred content"
            selected_diverse.extend(additional_diverse)
        
        result = selected_preferred + selected_diverse
        
        return result
    
    def get_user_stats(self, user_id: str) -> Dict:
        profile = self._load_user_profile(user_id)
        
        total_interactions = profile['total_interactions']
        bias_preferences = profile['bias_preferences']
        
        if total_interactions == 0:
            return {'status': 'new_user', 'dominant_bias': 'neutral', 'total_interactions': 0}
        
        dominant_bias = max(bias_preferences.keys(), key=lambda k: bias_preferences[k]) if bias_preferences else 'neutral'
        
        return {
            'status': 'active_user',
            'dominant_bias': dominant_bias,
            'total_interactions': total_interactions,
            'bias_distribution': bias_preferences
        }

class AdvancedNewsAnalysisApp:
    def __init__(self):
        self.fake_news_detector = EnhancedFakeNewsDetector(Config.FAKE_NEWS_MODEL_PATH)
        self.bias_analyzer = PoliticalBiasAnalyzer()
        self.historical_context = HistoricalContextProvider() 
        self.news_aggregator = NewsAggregator()
        self.credibility_scorer = EnhancedCredibilityScorer()
        self.tri_summarizer = TriPerspectiveSummarizer(Config.GEMINI_API_KEY)   
        self.trend_predictor = TrendPredictor()
        self.claim_verifier = ClaimVerifier()
        self.diversity_controller = DiversityController()
        
        if 'user_id' not in st.session_state:
            st.session_state.user_id = hashlib.md5(str(time.time()).encode()).hexdigest()[:8]
    
    @st.cache_data(ttl=1800) 
    def _cached_article_analysis(_self, article_hash: str, title: str, description: str,content: str, source: str, url: str) -> Dict:

        article = {
            'title': title,
            'description': description,
            'content': content,
            'source': source,
            'url': url
        }
        full_text = f"{title} {description}"
        fake_prediction = _self.fake_news_detector.predict(full_text)
        bias_scores = _self.bias_analyzer.analyze_bias(full_text)
        dominant_bias = _self.bias_analyzer.get_dominant_bias(bias_scores)
        claims = _self.claim_verifier.extract_claims(full_text)
        claim_verification = _self.claim_verifier.verify_claims(claims)
        credibility = _self.credibility_scorer.score_article_with_claims(article, fake_prediction, claim_verification)
        
        tri_summaries = _self.tri_summarizer.generate_tri_perspective_summaries(content or description, title)
        blob = TextBlob(full_text)
        sentiment = {
            'polarity': blob.sentiment.polarity,
            'subjectivity': blob.sentiment.subjectivity
        }
        
        return {
            'fake_news': {
                'prediction': fake_prediction[0],
                'confidence': fake_prediction[1]
            },
            'political_bias': {
                'scores': bias_scores,
                'dominant': dominant_bias
            },
            'credibility': credibility,
            'sentiment': sentiment,
            'claims': claims,
            'claim_verification': claim_verification,
            'tri_summaries': tri_summaries
        }
    
    def analyze_article_advanced(self, article: Dict) -> Dict:
        unique_article_identifier = f"{article['title']}{article.get('url', '')}"
        article_hash = hashlib.md5(unique_article_identifier.encode()).hexdigest()
        
        analysis_result = self._cached_article_analysis(
            article_hash,
            article['title'],
            article.get('description', ''),
            article.get('content', ''),
            article.get('source', ''),
            article.get('url', '')
        )
        analysis_result['article'] = article
        
        return analysis_result

class EnhancedFakeNewsDetector:
    def __init__(self, model_path: str):
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            st.error(f"Error loading fake news model: {e}")
            self.classifier = pipeline("text-classification", 
                                     model="cardiffnlp/twitter-roberta-base-sentiment-latest")
            self.use_fallback = True
        else:
            self.use_fallback = False

    def predict(self, text: str) -> Tuple[str, float]:
        if self.use_fallback:
            return self._fallback_prediction(text)
        
        try:
            inputs = self.tokenizer(
                text,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                pred = torch.argmax(probs, dim=-1)

            label = "FAKE" if pred.item() == 0 else "REAL"
            confidence = probs[0][pred].item()
            return label, confidence
        except Exception as e:
            return self._fallback_prediction(text)

    def _fallback_prediction(self, text: str) -> Tuple[str, float]:
        fake_indicators = [
            'breaking', 'urgent', 'shocking', 'unbelievable', 'miracle cure',
            'doctors hate', 'secret', 'government hiding', 'they don\'t want you to know'
        ]
        
        text_lower = text.lower()
        fake_score = sum(1 for indicator in fake_indicators if indicator in text_lower)
        
        try:
            sentiment = self.classifier(text[:500])
            if sentiment[0]['label'] == 'NEGATIVE' and fake_score > 2:
                return "FAKE", 0.7
            elif fake_score > 3:
                return "FAKE", 0.6
            else:
                return "REAL", 0.6
        except:
            return "REAL" if fake_score < 2 else "FAKE", 0.5

class PoliticalBiasAnalyzer:
    def __init__(self):
        self.keywords = Config.POLITICAL_KEYWORDS
        
    def analyze_bias(self, text: str) -> Dict[str, float]:
        text_lower = text.lower()
        scores = {'left': 0, 'right': 0, 'neutral': 0}
        
        for bias_type, keywords in self.keywords.items():
            for keyword in keywords:
                scores[bias_type] += text_lower.count(keyword)
        
        total = sum(scores.values())
        if total > 0:
            scores = {k: v/total for k, v in scores.items()}
        else:
            scores = {'left': 0.33, 'right': 0.33, 'neutral': 0.34}
            
        return scores
    
    def get_dominant_bias(self, scores: Dict[str, float]) -> str:
        return max(scores.keys(), key=lambda k: scores[k])

class RAGContextProvider:
    def __init__(self):
        try:
            self.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL)
            self.index = None
            self.articles_db = []
        except Exception as e:
            st.error(f"Error initializing RAG system: {e}")
            self.embedding_model = None
    
    def add_articles(self, articles: List[Dict]):
        if not self.embedding_model:
            return
            
        texts = [f"{article['title']} {article.get('description', '')}" 
                for article in articles]
        
        try:
            embeddings = self.embedding_model.encode(texts)
            
            if self.index is None:
                self.index = faiss.IndexFlatIP(embeddings.shape[1])
            
            self.index.add(embeddings.astype('float32'))
            self.articles_db.extend(articles)
        except Exception as e:
            st.error(f"Error adding articles to RAG: {e}")
    
    def get_context(self, query: str, top_k: int = 3) -> List[Dict]:
        if not self.embedding_model or self.index is None:
            return []
            
        try:
            query_embedding = self.embedding_model.encode([query])
            scores, indices = self.index.search(query_embedding.astype('float32'), top_k)
            
            context_articles = []
            for i, idx in enumerate(indices[0]):
                if idx < len(self.articles_db):
                    article = self.articles_db[idx].copy()
                    article['relevance_score'] = float(scores[0][i])
                    context_articles.append(article)
            
            return context_articles
        except Exception as e:
            return []

class NewsAggregator:
    def __init__(self):
        self.api_key = Config.NEWS_API_KEY
        self.cache = {}
        
    def _get_cache_key(self, query: str, category: str = None) -> str:
        return hashlib.md5(f"{query}_{category}".encode()).hexdigest()
    
    def _is_cache_valid(self, timestamp: float) -> bool:
        return time.time() - timestamp < Config.CACHE_DURATION
    
    def search_news(self, query: str, category: str = None, days_back: int = 7) -> List[Dict]:
        cache_key = self._get_cache_key(query, category)
        
        if cache_key in self.cache:
            cached_data, timestamp = self.cache[cache_key]
            if self._is_cache_valid(timestamp):
                return cached_data
        
        url = "https://newsapi.org/v2/everything"
        params = {
            'q': query,
            'apiKey': self.api_key,
            'language': 'en',
            'sortBy': 'relevancy',
            'pageSize': Config.MAX_ARTICLES_PER_QUERY,
            'from': (datetime.now() - timedelta(days=days_back)).isoformat()
        }
        
        if category:
            params['category'] = category
        
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            articles = []
            for article in data.get('articles', []):
                if article.get('title') and article.get('description'):
                    articles.append({
                        'title': article['title'],
                        'description': article['description'],
                        'content': article.get('content', ''),
                        'url': article['url'],
                        'source': article['source']['name'],
                        'published_at': article['publishedAt'],
                        'url_to_image': article.get('urlToImage', '')
                    })
            
            self.cache[cache_key] = (articles, time.time())
            return articles
            
        except requests.exceptions.RequestException as e:
            st.error(f"Error fetching news: {e}")
            return []
        except Exception as e:
            st.error(f"Unexpected error: {e}")
            return []
    
    def get_trending_topics(self) -> List[str]:
        url = "https://newsapi.org/v2/top-headlines"
        params = {
            'apiKey': self.api_key,
            'language': 'en',
            'pageSize': 50
        }
        
        try:
            response = requests.get(url, params=params)
            response.raise_for_status()
            data = response.json()
            
            all_words = []
            for article in data.get('articles', []):
                title = article.get('title', '')
                words = re.findall(r'\b[A-Za-z]{4,}\b', title)
                all_words.extend([word.lower() for word in words])
            
            stop_words = {'news', 'says', 'said', 'will', 'new', 'first', 'after', 'over', 'more'}
            word_counts = Counter([word for word in all_words if word not in stop_words])
            
            return [word for word, count in word_counts.most_common(10)]
            
        except Exception as e:
            st.error(f"Error getting trending topics: {e}")
            return []

class EnhancedCredibilityScorer:
    def __init__(self):
        self.source_ratings = {
            'Reuters': 0.95, 'Associated Press': 0.95, 'BBC News': 0.90,
            'The Guardian': 0.85, 'The New York Times': 0.85, 'CNN': 0.80,
            'NPR': 0.90, 'PBS NewsHour': 0.90, 'The Wall Street Journal': 0.85,
            'USA Today': 0.75, 'ABC News': 0.75, 'CBS News': 0.75,
            'NBC News': 0.75, 'Time': 0.70, 'Newsweek': 0.70,
            'Fox News': 0.60, 'MSNBC': 0.65, 'The Daily Mail': 0.50,
            'New York Post': 0.55, 'The Sun': 0.45
        }
    
    def score_article_with_claims(self, article: Dict, fake_prediction: Tuple[str, float], 
                                  claim_verification: Dict[str, str]) -> Dict:
        score = 0.5
        
        source = article.get('source', '')
        source_score = self.source_ratings.get(source, 0.6)
        
        fake_label, fake_confidence = fake_prediction
        if fake_label == "FAKE":
            fake_impact = -(fake_confidence * 0.3)
        else:
            fake_impact = fake_confidence * 0.2
        
        # Enhanced claim verification with penalty system
        claim_score = self._calculate_claim_score_with_penalty(claim_verification)
        
        content_score = self._assess_content_quality(article)
        
        # Adjusted weighting to account for claim penalties
        if claim_score < 0.2:  # Heavy penalty applied
            final_score = min(0.3, claim_score + source_score * 0.1)  # Cap at 0.3 for disputed claims
        else:
            final_score = (source_score * 0.3) + (0.5 + fake_impact) * 0.3 + (claim_score * 0.3) + (content_score * 0.1)
        
        final_score = max(0, min(1, final_score))
        
        return {
            'overall_score': final_score,
            'source_score': source_score,
            'fake_news_score': fake_confidence if fake_label == "REAL" else 1 - fake_confidence,
            'claim_verification_score': claim_score,
            'content_quality_score': content_score,
            'credibility_level': self._get_credibility_level(final_score),
            'has_disputed_claims': any(status == 'DISPUTED' for status in claim_verification.values())
        }
    
    def _calculate_claim_score_with_penalty(self, claim_verification: Dict[str, str]) -> float:
        """Enhanced claim scoring with heavy penalty for disputed claims"""
        if not claim_verification:
            return 0.5
        
        statuses = list(claim_verification.values())
        
        # Apply heavy penalty if any claim is disputed
        if "DISPUTED" in statuses:
            disputed_count = statuses.count("DISPUTED")
            total_claims = len(statuses)
            # Heavy penalty: each disputed claim reduces score significantly
            penalty = 0.8 * (disputed_count / total_claims)
            return max(0.1, 0.3 - penalty)  # Minimum 0.1, maximum 0.3 for disputed content
        
        # Normal scoring for non-disputed claims
        scores = {
            'VERIFIED': 1.0,
            'MIXED': 0.6,
            'UNVERIFIED': 0.5
        }
        
        total_score = sum(scores.get(status, 0.5) for status in statuses)
        return total_score / len(statuses)
    
    def _assess_content_quality(self, article: Dict) -> float:
        score = 0.5
        
        if len(article.get('description', '')) > 50:
            score += 0.1
        if len(article.get('content', '')) > 200:
            score += 0.1
        
        title = article.get('title', '').lower()
        clickbait_words = ['shocking', 'unbelievable', 'you won\'t believe', 'amazing', 'incredible']
        if any(word in title for word in clickbait_words):
            score -= 0.2
        
        if not title.isupper() and title.count('!') <= 2:
            score += 0.1
        
        return max(0, min(1, score))
    
    def _get_credibility_level(self, score: float) -> str:
        if score >= 0.8:
            return "HIGH"
        elif score >= 0.6:
            return "MEDIUM"
        elif score >= 0.4:
            return "LOW"
        else:
            return "VERY LOW"

# Historical Context Provider (Replaces RAG for better value)
class HistoricalContextProvider:
    def __init__(self):
        self.historical_events = self._load_historical_events()
        self.embedding_model = None
        self.historical_index = None
        self._init_historical_search()
    
    def _load_historical_events(self) -> List[Dict]:
        """Load curated historical events for context"""
        # This would ideally load from a comprehensive database
        # For now, using a sample of significant events
        return [
            {
                'event': 'COVID-19 Pandemic',
                'date': '2020-2023',
                'description': 'Global pandemic that reshaped healthcare, economy, and society',
                'keywords': ['pandemic', 'covid', 'virus', 'health', 'lockdown', 'vaccine']
            },
            {
                'event': '2008 Financial Crisis',
                'date': '2008-2009',
                'description': 'Global financial crisis triggered by housing bubble collapse',
                'keywords': ['financial', 'crisis', 'recession', 'banking', 'mortgage', 'economy']
            },
            {
                'event': 'Climate Change Agreements',
                'date': '1997-present',
                'description': 'International efforts to address climate change including Kyoto and Paris agreements',
                'keywords': ['climate', 'environment', 'carbon', 'emissions', 'global warming', 'paris']
            },
            {
                'event': 'Social Media Revolution',
                'date': '2004-present',
                'description': 'Rise of social media platforms transforming communication and information sharing',
                'keywords': ['social media', 'facebook', 'twitter', 'information', 'digital', 'platform']
            },
            {
                'event': 'AI and Machine Learning Boom',
                'date': '2010-present',
                'description': 'Rapid advancement in artificial intelligence and machine learning technologies',
                'keywords': ['artificial intelligence', 'machine learning', 'AI', 'technology', 'automation']
            }
        ]
    
    def _init_historical_search(self):
        """Initialize embedding search for historical events"""
        try:
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL)
            
            # Create embeddings for historical events
            historical_texts = [f"{event['event']} {event['description']} {' '.join(event['keywords'])}" 
                              for event in self.historical_events]
            
            embeddings = self.embedding_model.encode(historical_texts)
            
            import faiss
            self.historical_index = faiss.IndexFlatIP(embeddings.shape[1])
            self.historical_index.add(embeddings.astype('float32'))
            
        except Exception as e:
            st.warning(f"Historical context search initialization failed: {e}")
    
    @st.cache_data(ttl=3600)
    def get_historical_context(_self, query: str, top_k: int = 2) -> List[Dict]:
        """Get historical context for a news query (CACHED)"""
        if not _self.embedding_model or _self.historical_index is None:
            return _self._keyword_based_context(query)
        
        try:
            query_embedding = _self.embedding_model.encode([query])
            scores, indices = _self.historical_index.search(query_embedding.astype('float32'), top_k)
            
            context_events = []
            for i, idx in enumerate(indices[0]):
                if idx < len(_self.historical_events) and scores[0][i] > 0.3:  # Relevance threshold
                    event = _self.historical_events[idx].copy()
                    event['relevance_score'] = float(scores[0][i])
                    context_events.append(event)
            
            return context_events
            
        except Exception as e:
            return _self._keyword_based_context(query)
    
    def _keyword_based_context(self, query: str) -> List[Dict]:
        """Fallback keyword-based historical context"""
        query_lower = query.lower()
        matching_events = []
        
        for event in self.historical_events:
            keywords = event['keywords']
            matches = sum(1 for keyword in keywords if keyword in query_lower)
            
            if matches > 0:
                event_copy = event.copy()
                event_copy['relevance_score'] = matches / len(keywords)
                matching_events.append(event_copy)
        matching_events.sort(key=lambda x: x['relevance_score'], reverse=True)
        return matching_events[:2]
    
def main():

    st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .tri-summary {
        background-color: #f8f9fa;
        color: #343a40;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid;
    }
    .left-summary {
        border-left-color: #007bff;
    }
    .right-summary {
        border-left-color: #dc3545;
    }
    .neutral-summary {
        border-left-color: #6c757d;
    }
    .trend-indicator {
        font-size: 1.5em;
        font-weight: bold;
    }
    .claim-verified {
        background-color: #d4edda;
        color: #155724;
        padding: 0.2rem 0.4rem;
        border-radius: 0.2rem;
    }
    .claim-disputed {
        background-color: #f8d7da;
        color: #721c24;
        padding: 0.2rem 0.4rem;
        border-radius: 0.2rem;
    }
    .claim-unverified {
        background-color: #fff3cd;
        color: #856404;
        padding: 0.2rem 0.4rem;
        border-radius: 0.2rem;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Initialize the app
    if 'app' not in st.session_state:
        with st.spinner("🚀 Initializing Advanced AI News Analysis System..."):
            st.session_state.app = AdvancedNewsAnalysisApp()
    
    app = st.session_state.app
    
    # Sidebar
    st.sidebar.title("🔍 Advanced Search & Controls")
    
    # Search functionality
    search_query = st.sidebar.text_input("Search News Topic:", placeholder="Enter keywords...")
    
    # NEW: Diversity Dial
    st.sidebar.subheader("🎚️ Diversity Control")
    diversity_level = st.sidebar.slider(
        "Perspective Diversity", 
        0.0, 1.0, 0.5, 0.1,
        help="0 = Show articles matching your preferences, 1 = Show diverse viewpoints"
    )
    
    st.sidebar.subheader("🔧 Filters")
    days_back = st.sidebar.slider("Days back", 1, 30, 7)
    show_fake_only = st.sidebar.checkbox("Show only potential fake news")
    credibility_filter = st.sidebar.selectbox(
        "Minimum credibility level",
        ["ALL", "HIGH", "MEDIUM", "LOW", "VERY LOW"]
    )
    bias_filter = st.sidebar.selectbox(
        "Political bias filter",
        ["ALL", "LEFT", "RIGHT", "NEUTRAL"]
    )
    
    st.sidebar.subheader("🚀 Advanced Features")
    enable_tri_summaries = st.sidebar.checkbox("Tri-Perspective Summaries", value=True)
    enable_claim_verification = st.sidebar.checkbox("Claim Verification", value=True)
    enable_trend_prediction = st.sidebar.checkbox("Trend Prediction", value=True)

    st.title("Advanced AI News Analysis")
    st.markdown("AI-powered news aggregation with bias detection, claim verification, and predictive insights.")
    st.sidebar.title("Search & Controls")
    st.sidebar.subheader("Analysis Features")
    
    user_stats = app.diversity_controller.get_user_stats(st.session_state.user_id)
    
    available_features = []
    if PROPHET_AVAILABLE:
        available_features.append("📈 Advanced Trend Prediction")
    else:
        available_features.append("📈 Basic Trend Analysis")
    
    if VW_AVAILABLE:
        available_features.append("🎚️ ML-powered Diversity Control")
    else:
        available_features.append("🎚️ Simple Diversity Control")
    
    if SPACY_AVAILABLE:
        available_features.append("🔍 Advanced Claim Extraction")
    else:
        available_features.append("🔍 Basic Claim Extraction")
    
    if FEEDPARSER_AVAILABLE:
        available_features.append("✅ Live Fact-checking")
    else:
        available_features.append("✅ Mock Fact-checking")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if user_stats['status'] == 'new_user':
            st.info(f"👤 New User: {st.session_state.user_id} | Diversity: {diversity_level:.1f} | Learning your preferences...")
        else:
            st.info(f"👤 User: {st.session_state.user_id} | Diversity: {diversity_level:.1f} | Preferred: {user_stats['dominant_bias'].title()} | Interactions: {user_stats['total_interactions']}")
    
    with col2:
        with st.expander("🔧 System Status"):
            for feature in available_features:
                st.write(f"- {feature}")
    
    if st.button("🔥 Show Trending Topics with Predictions"):
        with st.spinner("Fetching trending topics and predictions..."):
            trending = app.news_aggregator.get_trending_topics()
            if trending:
                st.subheader("📈 Trending Topics with Trend Predictions")
                article_counts = {}
                for topic in trending:
                    articles = app.news_aggregator.search_news(topic, days_back=1)
                    article_counts[topic] = len(articles)
                if enable_trend_prediction:
                    trend_predictions = app.trend_predictor.get_trend_analysis(trending, article_counts)
                else:
                    trend_predictions = {topic: "→" for topic in trending}
                
                cols = st.columns(5)
                for i, topic in enumerate(trending[:10]):
                    with cols[i % 5]:
                        trend_arrow = trend_predictions.get(topic, "→")
                        if st.button(f"{trend_arrow} #{topic}", key=f"trend_{i}"):
                            search_query = topic
    
    if 'last_search' not in st.session_state:
        st.session_state.last_search = ""
    if 'displayed_articles' not in st.session_state:
        st.session_state.displayed_articles = []

    if search_query:
        current_search_key = f"{search_query}-{days_back}-{diversity_level}"
        if st.session_state.last_search != current_search_key:
            st.session_state.last_search = current_search_key
            st.session_state.displayed_articles = [] # Clear previous results
            
            with st.spinner(f"Searching and analyzing news for '{search_query}'..."):
                analysis_cache_key = f"analyzed_{search_query}_{days_back}"

                if analysis_cache_key not in st.session_state:
                    articles = app.news_aggregator.search_news(search_query, days_back=days_back)
                    if articles:
                        analyzed_articles = []
                        progress_bar = st.progress(0, text="Analyzing articles...")
                        for i, article in enumerate(articles):
                            analysis = app.analyze_article_advanced(article)
                            analyzed_articles.append(analysis)
                            progress_bar.progress((i + 1) / len(articles))
                        progress_bar.empty()
                        st.session_state[analysis_cache_key] = analyzed_articles
                    else:
                        st.session_state[analysis_cache_key] = []
                analyzed_articles = st.session_state.get(analysis_cache_key, [])
                if analyzed_articles:
                    st.session_state.displayed_articles = app.diversity_controller.apply_diversity_filter(
                        analyzed_articles, st.session_state.user_id, diversity_level
                    )
                else:
                    st.session_state.displayed_articles = []
        if not st.session_state.displayed_articles:
            st.warning("No articles found for this search query. Please try different keywords.")
        else:
            filtered_articles = st.session_state.displayed_articles
            
            if show_fake_only:
                filtered_articles = [a for a in filtered_articles if a['fake_news']['prediction'] == 'FAKE']
            
            if credibility_filter != "ALL":
                filtered_articles = [a for a in filtered_articles if a['credibility']['credibility_level'] == credibility_filter]
            
            if bias_filter != "ALL":
                filtered_articles = [a for a in filtered_articles if a['political_bias']['dominant'].upper() == bias_filter]

            st.subheader(f"Analysis Overview ({len(filtered_articles)} Articles)")

            col1, col2, col3, col4, col5 = st.columns(5)
                
            fake_count = sum(1 for a in filtered_articles if a['fake_news']['prediction'] == 'FAKE')
            high_cred_count = sum(1 for a in filtered_articles if a['credibility']['credibility_level'] == 'HIGH')
            verified_claims = sum(1 for a in filtered_articles for status in a.get('claim_verification', {}).values() if status == 'VERIFIED')
            disputed_claims = sum(1 for a in filtered_articles for status in a.get('claim_verification', {}).values() if status == 'DISPUTED')
            avg_confidence = np.mean([a['fake_news']['confidence'] for a in filtered_articles]) if filtered_articles else 0
                
            with col1:
                st.metric("Total Articles", len(filtered_articles))
            with col2:
                st.metric("Potential Fake", fake_count, delta=f"{fake_count/len(filtered_articles)*100:.1f}%" if filtered_articles else "0%")
            with col3:
                st.metric("High Credibility", high_cred_count)
            with col4:
                st.metric("Verified Claims", verified_claims)
            with col5:
                if disputed_claims > 0:
                    st.metric("⚠️ Disputed Claims", disputed_claims, delta="Warning")
                else:
                    st.metric("Avg Confidence", f"{avg_confidence:.2f}")
                
            if filtered_articles:
                st.subheader("📊 Analysis Overview")
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.markdown("##### Political Bias Distribution")
                    bias_data = [a['political_bias']['dominant'] for a in filtered_articles]
                    bias_counts = Counter(bias_data)
        
                    fig_bias = px.pie(
                        values=list(bias_counts.values()),
                        names=list(bias_counts.keys()),
                        color_discrete_map={'left': '#007bff', 'right': '#dc3545', 'neutral': '#6c757d'}
                        )
                    fig_bias.update_layout(margin=dict(l=20, r=20, t=30, b=20))
                    st.plotly_chart(fig_bias, use_container_width=True)
    
                with col2:
                    st.markdown("##### Credibility Distribution")
                    cred_data = [a['credibility']['credibility_level'] for a in filtered_articles]
                    cred_counts = Counter(cred_data)
        
                    fig_cred = px.bar(
                        x=list(cred_counts.keys()),
                        y=list(cred_counts.values()),
                        title="Credibility Distribution",
                        color=list(cred_counts.keys()),
                        color_discrete_map={'HIGH': '#28a745', 'MEDIUM': '#ffc107', 'LOW': '#fd7e14', 'VERY LOW': '#dc3545'}
                    )
                    fig_cred.update_layout(margin=dict(l=20, r=20, t=30, b=20))
                    st.plotly_chart(fig_cred, use_container_width=True)
    
                with col3:
                    st.markdown("##### Claim Verification Status")
                    all_verifications = [status for a in filtered_articles for status in a.get('claim_verification', {}).values()]
        
                    if all_verifications:
                        verif_counts = Counter(all_verifications)
                        fig_verif = px.pie(
                            values=list(verif_counts.values()),
                            names=list(verif_counts.keys()),
                            title="Claim Verification Status",
                            color_discrete_map={
                                'VERIFIED': '#28a745', 
                                'DISPUTED': '#dc3545', 
                                'MIXED': '#ffc107',
                                'UNVERIFIED': '#6c757d'
                            }
                        )
                        fig_verif.update_layout(margin=dict(l=20, r=20, t=30, b=20))
                        st.plotly_chart(fig_verif, use_container_width=True)

                st.subheader("🏛️ Historical Context & Background")
                historical_context = app.historical_context.get_historical_context(search_query, top_k=2)
                if historical_context:
                    st.write("**Related historical events and patterns:**")
                    for i, event in enumerate(historical_context):
                        with st.expander(f"📜 {event['event']} ({event['date']}) - Relevance: {event['relevance_score']:.2f}"):
                            st.write(f"**Period:** {event['date']}")
                            st.write(f"**Description:** {event['description']}")
                            st.write(f"**Key themes:** {', '.join(event['keywords'])}")
                            st.write("**Why this is relevant:** This historical context helps understand recurring patterns and long-term implications of current events.")
                else:
                    st.info("No significant historical parallels found for this topic.")
                
                st.subheader("📰 Advanced Article Analysis")
                
                for i, analysis in enumerate(filtered_articles):
                    article = analysis['article']
                    
                    app.diversity_controller.track_user_interaction(
                        st.session_state.user_id, 
                        analysis['political_bias']['dominant'], 
                        'view'
                    )

                    with st.expander(f"📄 {article['title']}", expanded=i < 1):
                        def clean_text(text: str) -> str:
                            if not text:
                                return ""
                            soup = BeautifulSoup(text, "html.parser")
                            clean = soup.get_text()
                            clean = re.sub(r'\s*\[\+\d+\s*chars\]$', '', clean)
                            return clean.strip()

                        col1, col2 = st.columns([2, 1], gap="large")
                        with col1:
                            st.markdown("##### Official Article Summary")
                            
                            article_summary = clean_text(article.get('description'))
                            st.write(article_summary or "No official summary available.")

                            st.divider()
                            if enable_tri_summaries and analysis.get('tri_summaries'):
                                st.write("##### 🎭 AI Tri-Perspective Analysis")
                                summaries = analysis['tri_summaries']

                                def create_toggleable_summary(perspective_name, summary_text, css_class, index):
                                    st.markdown(f'<div class="tri-summary {css_class}"><strong>{perspective_name}:</strong>', unsafe_allow_html=True)

                                    if not summary_text or len(summary_text) <= 200:
                                        st.write(summary_text or "No summary was generated.")
                                    else:
                                        toggle_key = f"toggle_{css_class}_{index}"
                                        show_full = st.toggle("Read full analysis", key=toggle_key)
                                        
                                        if show_full:
                                            st.write(summary_text)
                                        else:
                                            preview_text = summary_text[:200] + "..."
                                            st.write(preview_text)
                                    
                                    st.markdown("</div>", unsafe_allow_html=True)

                                create_toggleable_summary("🔵 Progressive Perspective", summaries.get('left'), "left-summary", i)
                                create_toggleable_summary("🔴 Conservative Perspective", summaries.get('right'), "right-summary", i)
                                create_toggleable_summary("⚪ Neutral Analysis", summaries.get('neutral'), "neutral-summary", i)

                        with col2:
                            st.markdown("##### Analysis Scores")
                            
                            fake_pred = analysis['fake_news']['prediction']
                            fake_conf = analysis['fake_news']['confidence']
                            if fake_pred == "FAKE":
                                st.error(f"🚨 **AI Prediction:** {fake_pred} ({fake_conf:.2f})")
                            else:
                                st.success(f"✅ **AI Prediction:** {fake_pred} ({fake_conf:.2f})")
                            
                            st.divider()
                            
                            cred_level = analysis['credibility']['credibility_level']
                            cred_score = analysis['credibility']['overall_score']
                            st.write(f"**Credibility:** {cred_level} ({cred_score:.2f})")
                            if st.toggle("Show Credibility Breakdown", key=f"cred_toggle_{i}"):
                                st.write(f"Source Score: {analysis['credibility']['source_score']:.2f}")
                                st.write(f"Content Quality: {analysis['credibility']['content_quality_score']:.2f}")
                                st.write(f"Claim Score: {analysis['credibility']['claim_verification_score']:.2f}")

                            st.divider()
                            bias = analysis['political_bias']['dominant']
                            st.write(f"**Political Lean:** {bias.upper()}")
                            st.progress(analysis['political_bias']['scores'].get(bias.lower(), 0))

                            st.divider()
                            sentiment = analysis['sentiment']
                            polarity = sentiment['polarity']
                            if polarity > 0.1:
                                st.write(f"**Tone:** 😊 Positive ({polarity:.2f})")
                            elif polarity < -0.1:
                                st.write(f"**Tone:** 😟 Negative ({polarity:.2f})")
                            else:
                                st.write(f"**Tone:** 😐 Neutral ({polarity:.2f})")
                            
                            st.write(f"**Subjectivity:** {sentiment['subjectivity']:.2f}")
                            st.progress(sentiment['subjectivity'])
                        
                        st.divider()
                        btn_col1, btn_col2 = st.columns(2)
                        with btn_col1:
                            st.link_button("🔗 Read Full Article", article['url'], use_container_width=True)
                        with btn_col2:
                            if st.button("📝 Mark as Deep Read", key=f"deep_{i}", use_container_width=True):
                                app.diversity_controller.track_user_interaction(st.session_state.user_id, analysis['political_bias']['dominant'], 'long_read')
                                st.success("Interaction logged for personalization.")
                                
                        with col2:
                            fake_pred = analysis['fake_news']['prediction']
                            fake_conf = analysis['fake_news']['confidence']
                            
                            if fake_pred == "FAKE":
                                st.error(f"🚨 {fake_pred} ({fake_conf:.2f})")
                            else:
                                st.success(f"✅ {fake_pred} ({fake_conf:.2f})")
                            
                            cred_level = analysis['credibility']['credibility_level']
                            cred_score = analysis['credibility']['overall_score']
                            
                            if cred_level == "HIGH":
                                st.success(f"🏆 Credibility: {cred_level} ({cred_score:.2f})")
                            elif cred_level == "MEDIUM":
                                st.warning(f"⚡ Credibility: {cred_level} ({cred_score:.2f})")
                            else:
                                st.error(f"⚠️ Credibility: {cred_level} ({cred_score:.2f})")
                            
                            st.write("**Credibility Breakdown:**")
                            st.write(f"Source: {analysis['credibility']['source_score']:.2f}")
                            st.write(f"Content: {analysis['credibility']['content_quality_score']:.2f}")
                            if 'claim_verification_score' in analysis['credibility']:
                                st.write(f"Claims: {analysis['credibility']['claim_verification_score']:.2f}")
                            st.write(f"AI Score: {analysis['credibility']['fake_news_score']:.2f}")

                            if analysis['credibility'].get('has_disputed_claims'):
                                st.error("⚠️ Contains disputed claims")
                            
                            bias = analysis['political_bias']['dominant']
                            bias_scores = analysis['political_bias']['scores']
                            
                            st.write(f"**Political Lean:** {bias.upper()}")
                            
                            if bias.lower() == 'left':
                                st.markdown("🔵 **Progressive Lean**")
                            elif bias.lower() == 'right':
                                st.markdown("🔴 **Conservative Lean**")
                            else:
                                st.markdown("⚪ **Neutral Reporting**")
                            
                            st.write(f"L: {bias_scores['left']:.2f} | R: {bias_scores['right']:.2f} | N: {bias_scores['neutral']:.2f}")
                            
                            sentiment = analysis['sentiment']
                            polarity = sentiment['polarity']
                            
                            if polarity > 0.1:
                                st.write(f"**Tone:** 😊 Positive ({polarity:.2f})")
                            elif polarity < -0.1:
                                st.write(f"**Tone:** 😟 Negative ({polarity:.2f})")
                            else:
                                st.write(f"**Tone:** 😐 Neutral ({polarity:.2f})")
                            
                            st.write(f"**Subjectivity:** {sentiment['subjectivity']:.2f}")
                        
                        quality_indicators = []
                        if analysis['credibility']['credibility_level'] == 'HIGH':
                            quality_indicators.append("🏆 High Credibility")
                        if analysis['fake_news']['prediction'] == 'REAL' and analysis['fake_news']['confidence'] > 0.8:
                            quality_indicators.append("✅ Authentic Content")
                        if any(status == 'VERIFIED' for status in analysis.get('claim_verification', {}).values()):
                            quality_indicators.append("🔍 Verified Claims")
                        if analysis['credibility']['source_score'] > 0.8:
                            quality_indicators.append("📰 Reputable Source")
                        
                        if quality_indicators:
                            st.success(f"**Quality Indicators:** {' | '.join(quality_indicators)}")
                        
                        # Warning indicators
                        warning_indicators = []
                        if analysis['fake_news']['prediction'] == 'FAKE':
                            warning_indicators.append("🚨 Potentially Fake")
                        if analysis['credibility'].get('has_disputed_claims'):
                            warning_indicators.append("❌ Disputed Claims")
                        if analysis['credibility']['credibility_level'] in ['LOW', 'VERY LOW']:
                            warning_indicators.append("⚠️ Low Credibility")
                        
                        if warning_indicators:
                            st.error(f"**Warning Signs:** {' | '.join(warning_indicators)}")
            
                else:
                    st.warning("No articles found for this search query.")
    
    else:
        st.markdown("""
        ## Welcome to the Advanced AI News Analysis System! 
        
        ### **Revolutionary Features**
        
        #### **Tri-Perspective Summaries**
        See how the same story is framed from progressive, conservative, and neutral viewpoints.
        
        #### **Predictive Trend Analysis**
        Discover which topics are gaining momentum (↑), maintaining (→), or losing attention (↓).
        
        #### **Automated Claim Verification**
        Real-time fact-checking against trusted sources like Snopes and PolitiFact.
        
        #### **Diversity Dial**
        Control your exposure to different perspectives - from echo chamber to maximum diversity.
        
        ### **Core Features**
        - **Advanced Fake News Detection**: Multi-model AI classification
        - **Political Bias Analysis**: Granular left/right/neutral scoring
        - **Enhanced Credibility Scoring**: Source reliability + claim verification
        - **RAG Context System**: Semantic similarity for related articles
        - **Real-time News Aggregation**: Live feeds from multiple sources
        
    
        ### **How to Use**
        1. **Enter a search topic** in the sidebar
        2. **Adjust the diversity dial** to control perspective variety
        3. **Enable advanced features** you want to use
        4. **Apply filters** as needed
        5. **Explore trending topics** with predictions
        6. **Analyze individual articles** with comprehensive insights
        
        ### 🎮 **Advanced Controls**
        - **Diversity Dial**: 0 = Your preferences, 1 = Maximum diversity
        - **Tri-Perspective**: See left/right/neutral summaries
        - **Claim Verification**: Fact-check key claims
        - **Trend Prediction**: Future topic momentum
        
        **Start by entering a search term and adjusting your diversity preference!**
        """)
        
        st.subheader("Current System Capabilities")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**✅ Available Features:**")
            st.write("- ✅ Fake News Detection")
            st.write("- ✅ Political Bias Analysis")
            st.write("- ✅ Credibility Scoring")
            st.write("- ✅ RAG Context System")
            st.write("- ✅ News Aggregation")
            st.write("- ✅ Basic Diversity Control")
            
        with col2:
            st.write("**Enhanced Features:**")
            st.write("- ✅ Advanced Trend Prediction")
            st.write("- ✅ ML-powered Diversity")
            st.write("- ✅ Advanced Claim Extraction")
            st.write("- ✅ Live Fact-checking")
            st.write("- ✅ Tri-Perspective Summaries")

if __name__ == "__main__":

    main()