import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import nltk
import torch
from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# NLTK data download core components
@st.cache_resource
def download_nltk_data():
    nltk.download('punkt')
    nltk.download('punkt_tab')

download_nltk_data()

# Page Configuration
st.set_page_config(page_title="StoryArc | AI Emotion Tracker", page_icon="📖", layout="wide")

# Custom CSS for styling
st.markdown("""
    <style>
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #007bff; color: white; }
    .upload-text { font-size: 14px; color: #666; }
    .emotion-tag { padding: 4px 10px; border-radius: 4px; font-weight: bold; display: inline-block; }
    </style>
    """, unsafe_allow_html=True)

# Main Header
st.title("📖 StoryArc: Emotional Arc Visualizer")
st.markdown("---")

# Sidebar - Team Info
with st.sidebar:
    st.header("Project Details")
    st.subheader("Developed By:")
    st.success("✨ Minahil Zahra")
    st.success("✨ Sara ")
    st.success("✨ Abu Huraira")
    st.success("✨ Hasnat")
    st.markdown("---")
    st.caption("© 2026 | AppDrive Studio")

# ----------------- BACKEND AI LOGIC (Integrated) -----------------

@st.cache_resource
def load_model():
    model_name = "SamLowe/roberta-base-go_emotions"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device

def chunk_text(text, max_words=200):
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]

def get_sentences(chunk, offset=0):
    sentences = sent_tokenize(chunk)
    results = []
    pos = 0
    for s in sentences:
        start = chunk.find(s, pos)
        end = start + len(s)
        pos = end
        results.append({"text": s, "start": offset + start, "end": offset + end})
    return results

def predict(sentences, tokenizer, model, device, batch_size=16):
    results = []
    labels = model.config.id2label
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i:i + batch_size]
        texts = [x["text"] for x in batch]
        inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=1).cpu().numpy()
        for j, prob in enumerate(probs):
            label_id = np.argmax(prob)
            results.append({
                "sentence": batch[j]["text"],
                "emotion": labels[label_id],
                "confidence": float(prob[label_id])
            })
    return results

# ----------------- MAIN LAYOUT -----------------
col1, col2 = st.columns([1, 1.2])

with col1:
    st.subheader("Step 1: Provide Your Story")
    
    input_method = st.radio("Choose Input Method:", ("Manual Text", "Upload File (.txt)"))
    final_text = "" 

    if input_method == "Manual Text":
        final_text = st.text_area("Paste your story here:", height=300, placeholder="Once upon a time...")
    else:
        uploaded_file = st.file_uploader("Upload your story file", type=["txt"])
        if uploaded_file is not None:
            final_text = str(uploaded_file.read(), "utf-8")
            st.info("File uploaded successfully!")

    analyze_btn = st.button("Generate Emotional Arc")

with col2:
    st.subheader("Step 2: Analysis Results")
    
    if analyze_btn:
        if final_text.strip():
            with st.spinner("AI Engine is downloading/loading model & processing the story..."):
                
            
                tokenizer, model, device = load_model()
                
                # 2. Process Text into Sentences
                chunks = chunk_text(final_text)
                all_sentences = []
                offset = 0
                for chunk in chunks:
                    sentences = get_sentences(chunk, offset)
                    all_sentences.extend(sentences)
                    offset += len(chunk)
                
             
                predictions = predict(all_sentences, tokenizer, model, device)
                
                st.success("Analysis Complete!")
                
              
                df = pd.DataFrame(predictions)
                negatives = ['sadness', 'anger', 'fear', 'disappointment', 'remorse']
                df['score'] = df.apply(lambda x: -x['confidence'] if x['emotion'] in negatives else x['confidence'], axis=1)
                df['smoothed_score'] = df['score'].rolling(window=3, min_periods=1).mean()
                
                st.write("### Emotional Flow Visualization:")
                fig, ax = plt.subplots(figsize=(10, 4.5))
                ax.plot(df.index, df['smoothed_score'], color='#007bff', linewidth=2, marker='o', label='Emotional Flow')
                ax.axhline(0, color='black', linestyle='--', alpha=0.3)
                ax.set_title('Story Emotional Arc (Narrative Progression)')
                ax.set_xlabel('Story Timeline (Sentence Index)')
                ax.set_ylabel('Sentiment (Negative <--> Positive)')
                ax.grid(True, alpha=0.3)
                ax.legend()
              
                st.pyplot(fig)
                
           
                color_map = {
                    "joy": "#fff176", "sadness": "#64b5f6", "anger": "#ef5350", 
                    "fear": "#b39ddb", "neutral": "#e0e0e0", "amusement": "#ffab91", 
                    "confusion": "#ce93d8", "disappointment": "#b0bec5", "remorse": "#a5d6a7"
                }
                
              
                st.write("### Line-by-Line Emotion Breakdown:")
                for item in predictions:
                    emotion = item['emotion']
                    bg_color = color_map.get(emotion, "#e0e0e0")
                    
                    
                    st.markdown(f"""
                    <p style='margin-bottom:5px;'>
                        <strong>Text:</strong> {item['sentence']}<br>
                        <span class='emotion-tag' style='background-color:{bg_color}; color:black;'>
                            {emotion.upper()} ({item['confidence']:.2%})
                        </span>
                    </p>
                    <hr style='margin:10px 0;'>
                    """, unsafe_allow_html=True)
                    
        else:
            st.error("Please provide text or upload a file first.")
    else:
        st.info("Results will appear here after analysis.")