\# 📞 Customer Support Intelligence System



An end-to-end AI-powered Customer Support Analytics System built using modern NLP models and modular architecture.



This project analyzes customer–agent conversations and automatically generates:



\- 📝 Abstractive Summary  

\- 😊 Emotion Detection (Customer \& Agent)  

\- 🏷 Telecom Topic Classification  

\- 🎛 Interactive Streamlit Dashboard  



---



\## 🚀 Key Features



\- BART-based summarization  

\- Emotion detection (Calm / Angry / Neutral)  

\- Zero-shot telecom topic classification  

\- Clean OOP modular architecture  

\- Streamlit UI separated from business logic  

\- Production-ready design  



---



\## classificationProject Structure





CustomerSupportAI/

│

├── summarization.py

├── sentiment\_analysis.py

├── topic\_.py

├── streamlit\_UI.py

├── data\_preparation/

│ └── structured\_conversations.json

├── requirements.txt

└── README.md





---



\## Models Used



| Task | Model |

|------|--------|

| Summarization | sshleifer/distilbart-cnn-12-6 |

| Emotion Detection | j-hartmann/emotion-english-distilroberta-base |

| Topic Classification | facebook/bart-large-mnli |



---



\## Telecom Topic Categories



The system classifies conversations into one of the following 10 categories:



1\. Internet connectivity issue  

2\. Slow internet speed  

3\. Router or hardware problem  

4\. New installation or relocation request  

5\. Billing or payment issue  

6\. Plan or subscription problem  

7\. Service outage in area  

8\. Account or login issue  

9\. Complaint escalation  

10\. Connection cancellation or refund  



---



\## Installation





\### 1 Clone Repository





```bash

git clone https://github.com/yourusername/customer-support-ai.git

cd customer-support-ai



2 Create Virtual Environment

python -m venv venv

venv\\Scripts\\activate   # Windows



3 Install Dependencies

pip install -r requirements.txt





&nbsp;Recommended requirements.txt

torch==2.2.2+cpu

torchvision==0.17.2+cpu

torchaudio==2.2.2+cpu

transformers==4.41.2

numpy<2

streamlit

sentence-transformers





▶ Run Streamlit Dashboard

streamlit run streamlit\_UI.py



Open in browser:

http://localhost:8501





Input Format



The system expects a JSON list of conversation messages:



\[

&nbsp; {

&nbsp;   "speaker": "customer",

&nbsp;   "text": "I would like to cancel my broadband connection."

&nbsp; },

&nbsp; {

&nbsp;   "speaker": "agent",

&nbsp;   "text": "Your cancellation request has been registered."

&nbsp; }

]



Output Example



Summary of conversation

Customer Emotion (ANGRY / CALM / NEUTRAL)

Agent Emotion

Predicted Telecom Topic

Confidence score





👨‍💻 Author



Sajid Choudhary

AI Engineer | NLP | Generative AI | LLM Systems

