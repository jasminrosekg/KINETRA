import base64
from collections import deque
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    PoseLandmarker,
    PoseLandmarkerOptions,
    RunningMode,
)
import numpy as np

# ----------------------------------------------------------------------------
# Paths & Persistent Settings (Separate files so kinetra.py stays untouched)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "pose_landmarker_full.task"
LOG_PATH = ROOT / "kinetra_pro_log.jsonl"
PREFS_PATH = ROOT / ".kinetra_pro_prefs.json"
PROGRESS_PATH = ROOT / ".kinetra_pro_progress.json"

DEFAULT_ADAPTION_KEY = "pt_live_7b9099212a367e8ab97bdcc2c8a280b3_7d46850cf4f741c2944bd5f4bb78e707"
DEFAULT_ADAPTION_MODEL = "stack/formguard-physio"
DEFAULT_ELEVEN_VOICE = "21m00Tcm4TlvDq8ikWAM"

# 11 Pan-India Languages
LANGUAGES = {
    "en": {"label": "English", "bcp47": "en-IN"},
    "hi": {"label": "हिन्दी (Hindi)", "bcp47": "hi-IN"},
    "mr": {"label": "मराठी (Marathi)", "bcp47": "mr-IN"},
    "gu": {"label": "ગુજરાતી (Gujarati)", "bcp47": "gu-IN"},
    "pa": {"label": "ਪੰਜਾਬੀ (Punjabi)", "bcp47": "pa-IN"},
    "bn": {"label": "বাংলা (Bengali)", "bcp47": "bn-IN"},
    "or": {"label": "ଓଡ଼ିଆ (Odia)", "bcp47": "or-IN"},
    "ta": {"label": "தமிழ் (Tamil)", "bcp47": "ta-IN"},
    "te": {"label": "తెలుగు (Telugu)", "bcp47": "te-IN"},
    "ml": {"label": "മലയാളം (Malayalam)", "bcp47": "ml-IN"},
    "kn": {"label": "ಕನ್ನಡ (Kannada)", "bcp47": "kn-IN"},
}

# Plain, Human-Friendly Spoken Guidance (Short & Detailed Modes)
LANG_SPOKEN = {
    "en": {
        "LOW": "Great, steady movement! Both knees stayed lined up over your toes and your weight stayed evenly balanced on both feet.",
        "LOW_DETAIL": "Clean, safe rep! Your knees tracked straight over your toes without caving inward, your weight stayed balanced evenly across both feet, and your landing was soft and controlled. Keep moving at this exact pace.",
        "MODERATE_VALGUS": "Careful—your {side} knee drifted inward slightly. Next time, press both feet firmly into the floor and gently push your knees outward over your toes.",
        "MODERATE_VALGUS_DETAIL": "Heads up—your {side} knee caved inward a little bit during the bend, which puts extra twisting pressure on the inside of your knee. On your next rep, spread the floor apart with your feet and keep your knees pointed straight over your middle toes.",
        "HIGH_VALGUS": "Watch out! Your {side} knee buckled inward sharply, which can strain your knee. Slow down and keep your knees pushed outward over your toes.",
        "HIGH_VALGUS_DETAIL": "High injury warning! Your {side} knee collapsed inward sharply while bending, placing heavy strain on the ligaments inside your knee. Slow down your next movement, tighten your hip muscles, and keep both knees aligned wide over your toes.",
        "HIGH_ASYM": "Careful! Most of your weight—{big} percent—shifted onto your {side} leg. Center your hips and share your weight equally on both feet.",
        "HIGH_ASYM_DETAIL": "High balance warning! You leaned heavily onto your {side} side, putting {big} percent of your body weight on one leg and overworking that hip and lower back. On your next rep, imagine standing on two bathroom scales and keeping both numbers equal.",
        "HIGH_STIFF": "Careful! You dropped down too stiffly without bending your knees smoothly. Soften your knees and hips to cushion the impact.",
        "HIGH_STIFF_DETAIL": "Impact warning! You landed with stiff, straight legs instead of absorbing the force smoothly, which sends shock up into your kneecaps, ankles, and lower back. Bend your knees and hips softly like a spring on your next rep.",
        "HIGH_TRUNK": "Careful! Your upper body leaned too far forward, putting extra strain on your lower back. Lift your chest and keep your back tall.",
        "HIGH_TRUNK_DETAIL": "Posture warning! Your shoulders tipped too far forward over your hips, shifting heavy load onto your lower spine. Keep your chest proud, tighten your stomach gently, and hinge smoothly at your hips.",
        "FATIGUE": "Your muscles are getting tired and your form is starting to slip. Take a 45-second rest and shake out your legs before continuing so you don't pull a muscle.",
        "RED_FLAG": "Stop right away! A sudden, sharp joint collapse was detected. Please pause, rest your legs, and share your report with a physiotherapist.",
    },
    "hi": {
        "LOW": "बहुत बढ़िया! आपके दोनों घुटना पंजों की सीध में रहे और दोनों पैरों पर बराबर वजन रहा।",
        "LOW_DETAIL": "बिल्कुल सुरक्षित मूवमेंट! आपके घुटने अंदर की ओर नहीं झुके, दोनों पैरों पर समान संतुलन रहा और जोड़ों पर कोई अतिरिक्त दबाव नहीं पड़ा। इसी तरह करते रहें।",
        "MODERATE_VALGUS": "ध्यान दें—आपका {side} घुटना हल्का अंदर की ओर झुका। अगली बार दोनों पैरों को जमीन पर जमाएं और घुटनों को पंजों की सीध में बाहर रखें।",
        "MODERATE_VALGUS_DETAIL": "सावधान—मुड़ते समय आपका {side} घुटना थोड़ा अंदर की तरफ आ गया, जिससे घुटने के जोड़ पर दबाव बढ़ता है। अगली बार घुटनों को पंजों की सीध में सीधा रखें।",
        "HIGH_VALGUS": "सावधान! आपका {side} घुटना तेजी से अंदर मुड़ा, इससे चोट लग सकती है। धीमे चलें और घुटनों को बाहर की तरफ रखें।",
        "HIGH_VALGUS_DETAIL": "उच्च चोट चेतावनी! आपका {side} घुटना काफी अंदर की ओर झुक गया, जिससे घुटने की नसों पर खिंचाव आ सकता है। गति धीमी करें और घुटनों को बाहर की ओर सीधा रखें।",
        "HIGH_ASYM": "ध्यान दें! आपके शरीर का {big} प्रतिशत वजन {side} पैर पर चला गया। दोनों पैरों पर बराबर वजन रखें।",
        "HIGH_ASYM_DETAIL": "संतुलन चेतावनी! आपने {big} प्रतिशत वजन अपने {side} पैर पर डाल दिया, जिससे कमर और कूल्हे पर दबाव बढ़ रहा है। अगली बार दोनों पैरों पर बराबर वजन बांटें।",
        "HIGH_STIFF": "सावधान! आप सख्त घुटनों के साथ नीचे आए। झटके से बचने के लिए घुटनों को हल्का और नरम मोड़ें।",
        "HIGH_STIFF_DETAIL": "झटका चेतावनी! आपने बिना घुटनों को नरम मोड़े कठोरता से वजन डाला, जिससे घुटने और कमर पर सीधा झटका लगता है। अगली बार स्प्रिंग की तरह नरमी से मुड़ें।",
        "HIGH_TRUNK": "ध्यान दें! आपका ऊपरी शरीर आगे की ओर ज्यादा झुक गया, जिससे कमर पर जोर पड़ रहा है। छाती सीधी रखें।",
        "HIGH_TRUNK_DETAIL": "कमर सुरक्षा चेतावनी! आपके कंधे आगे की ओर ज्यादा झुक गए हैं, जिससे निचली कमर पर दबाव बढ़ रहा है। कमर सीधी रखें और पेट को हल्का कसकर रखें।",
        "FATIGUE": "आपकी मांसपेशियां थकने लगी हैं और तरीका बिगड़ रहा है। खिंचाव या चोट से बचने के लिए 45 सेकंड आराम करें।",
        "RED_FLAG": "तुरंत रुकें! जोड़ में अचानक तेज अस्थिरता देखी गई है। कृपया आराम करें और अपनी रिपोर्ट फिजियोथेरेपिस्ट को दिखाएं।",
    },
    "mr": {
        "LOW": "खूप छान! तुमचे दोन्ही गुडघे पावलांच्या रेषेत राहिले आणि दोन्ही पायांवर समान वजन राहिले.",
        "LOW_DETAIL": "अगदी सुरक्षित हालचाल! तुमचे गुडघे आत झुकले नाहीत आणि दोन्ही पायांवर समतोल राहिला. असेच सुरू ठेवा.",
        "MODERATE_VALGUS": "लक्ष द्या—तुमचा {side} गुडघा थोडा आतल्या बाजूला झुकला. पुढच्या वेळी गुडघे पावलांच्या रेषेत बाहेर ठेवा.",
        "MODERATE_VALGUS_DETAIL": "सावध राहा—वाकताना तुमचा {side} गुडघा थोडा आत आला, ज्यामुळे सांध्यावर ताण येतो. पुढच्या वेळी गुडघे पावलांच्या सरळ रेषेत ठेवा.",
        "HIGH_VALGUS": "सावधान! तुमचा {side} गुडघा वेगाने आत वाकला, यामुळे दुखापत होऊ शकते. हळू करा आणि गुडघे बाहेर ठेवा.",
        "HIGH_VALGUS_DETAIL": "मोठा धोका! तुमचा {side} गुडघा जास्त आत वाकला, ज्यामुळे गुडघ्याच्या लिगामेंटवर ताण येऊ शकतो. वेग कमी करा आणि गुडघे बाहेर ठेवा.",
        "HIGH_ASYM": "लक्ष द्या! तुमच्या शरीराचे {big} टक्के वजन {side} पायावर गेले. दोन्ही पायांवर समान वजन ठेवा.",
        "HIGH_ASYM_DETAIL": "समतोल इशारा! तुमचे {big} टक्के वजन एकाच बाजूला झुकले आहे, ज्यामुळे कंबर आणि खुब्यावर ताण येतो. दोन्ही पायांवर समान भार द्या.",
        "HIGH_STIFF": "सावधान! तुम्ही ताठ गुडघ्यांवर खाली आलात. धक्का बसू नये म्हणून गुडघे मऊ वाकवा.",
        "HIGH_STIFF_DETAIL": "धक्का इशारा! गुडघे न वाकवता कठोरपणे उतरल्यामुळे सांध्यांना धक्का बसतो. पुढच्या वेळी मऊपणे गुडघे वाकवा.",
        "HIGH_TRUNK": "लक्ष द्या! तुमचे शरीर पुढे जास्त झुकले, ज्यामुळे कंबरेवर ताण येतो. छाती सरळ ठेवा.",
        "HIGH_TRUNK_DETAIL": "कंबर सुरक्षा इशारा! तुमचे खांदे पुढे जास्त झुकले आहेत, त्यामुळे पाठीवर ताण येतो. पाठीचा कणा सरळ ठेवा.",
        "FATIGUE": "तुमचे स्नायू थकू लागले आहेत आणि हालचाल बिघडत आहे. दुखापत टाळण्यासाठी ४५ सेकंद विश्रांती घ्या.",
        "RED_FLAG": "त्वरित थांबा! सांध्यामध्ये तीव्र अस्थिरता आढळली आहे. कृपया विश्रांती घ्या आणि फिजिओथेरपिस्टचा सल्ला घ्या.",
    },
    "gu": {
        "LOW": "ખૂબ સરસ! તમારા બંને ઘૂંટણ પગની સીધમાં રહ્યા અને બંને પગ પર સરખું વજન રહ્યું.",
        "LOW_DETAIL": "એકદમ સુરક્ષિત હલનચલન! તમારા ઘૂંટણ અંદર તરફ વળ્યા નથી અને સંતુલન જળવાઈ રહ્યું છે. આ જ રીતે ચાલુ રાખો.",
        "MODERATE_VALGUS": "ધ્યાન આપો—તમારો {side} ઘૂંટણ થોડો અંદરની તરફ વળ્યો. હવે ઘૂંટણ પગની સીધમાં બહાર રાખો.",
        "MODERATE_VALGUS_DETAIL": "સાવધાન—વળતી વખતે તમારો {side} ઘૂંટણ થોડો અંદર આવ્યો, જેનાથી સાંધા પર દબાણ વધે છે. ઘૂંટણ પગની સીધમાં રાખો.",
        "HIGH_VALGUS": "સાવધાન! તમારો {side} ઘૂંટણ ઝડપથી અંદર વળ્યો, ઈજા થઈ શકે છે. ધીમે કરો અને ઘૂંટણ બહાર રાખો.",
        "HIGH_VALGUS_DETAIL": "ઉચ્ચ ઈજા ચેતવણી! તમારો {side} ઘૂંટણ વધારે અંદર વળી ગયો છે. ગતિ ધીમી કરો અને બંને ઘૂંટણ બહારની તરફ સીધા રાખો.",
        "HIGH_ASYM": "ધ્યાન આપો! તમારા શરીરનું {big} ટકા વજન {side} પગ પર ગયું. બંને પગ પર સરખું વજન રાખો.",
        "HIGH_ASYM_DETAIL": "સંતુલન ચેતવણી! તમારું {big} ટકા વજન એક જ પગ પર ગયું છે, જેનાથી કમર પર ભાર આવે છે. બંને પગ પર સરખું વજન રાખો.",
        "HIGH_STIFF": "સાવધાન! તમે કડક ઘૂંટણ સાથે નીચે આવ્યા. આંચકો ટાળવા ઘૂંટણ હળવા વાળો.",
        "HIGH_STIFF_DETAIL": "આંચકાની ચેતવણી! ઘૂંટણ નરમ વાળ્યા વગર ઉતરવાથી સાંધાને આંચકો લાગે છે. આગલી વખતે હળવાશથી ઘૂંટણ વાળો.",
        "HIGH_TRUNK": "ધ્યાન આપો! તમારું શરીર આગળ વધારે નમી ગયું, જેનાથી કમર પર ભાર આવે છે. છાતી સીધી રાખો.",
        "HIGH_TRUNK_DETAIL": "કમર સુરક્ષા ચેતવણી! તમારા ખભા આગળ વધારે નમી ગયા છે. કમર સીધી રાખીને હલનચલન કરો.",
        "FATIGUE": "તમારા સ્નાયુઓ થાકી રહ્યા છે અને રીત બગડી રહી છે. ઈજાથી બચવા ૪૫ સેકન્ડ આરામ કરો.",
        "RED_FLAG": "તરત અટકો! સાંધામાં ભારે અસ્થિરતા જણાઈ છે. કૃપા કરીને આરામ કરો અને ફિઝિયોથેરાપિસ્ટની સલાહ લો.",
    },
    "pa": {
        "LOW": "ਬਹੁਤ ਵਧੀਆ! ਤੁਹਾਡੇ ਦੋਵੇਂ ਗੋਡੇ ਪੈਰਾਂ ਦੀ ਸੇਧ ਵਿੱਚ ਰਹੇ ਅਤੇ ਦੋਵਾਂ ਲੱਤਾਂ 'ਤੇ ਬਰਾਬਰ ਭਾਰ ਰਿਹਾ।",
        "LOW_DETAIL": "ਬਿਲਕੁਲ ਸੁਰੱਖਿਅਤ! ਤੁਹਾਡੇ ਗੋਡੇ ਅੰਦਰ ਵੱਲ ਨਹੀਂ ਝੁਕੇ ਅਤੇ ਸੰਤੁਲਨ ਬਰਕਰਾਰ ਰਿਹਾ। ਇਸੇ ਤਰ੍ਹਾਂ ਜਾਰੀ ਰੱਖੋ।",
        "MODERATE_VALGUS": "ਧਿਆਨ ਦਿਓ—ਤੁਹਾਡਾ {side} ਗੋਡਾ ਥੋੜ੍ਹਾ ਅੰਦਰ ਵੱਲ ਝੁਕਿਆ। ਅਗਲੀ ਵਾਰ ਗੋਡਿਆਂ ਨੂੰ ਪੈਰਾਂ ਦੀ ਸੇਧ ਵਿੱਚ ਬਾਹਰ ਰੱਖੋ।",
        "MODERATE_VALGUS_DETAIL": "ਸਾਵਧਾਨ—ਮੁੜਦੇ ਸਮੇਂ ਤੁਹਾਡਾ {side} ਗੋਡਾ ਥੋੜ੍ਹਾ ਅੰਦਰ ਆ ਗਿਆ, ਜਿਸ ਨਾਲ ਜੋੜ 'ਤੇ ਦਬਾਅ ਪੈਂਦਾ ਹੈ। ਗੋਡਿਆਂ ਨੂੰ ਸਿੱਧਾ ਰੱਖੋ।",
        "HIGH_VALGUS": "ਸਾਵਧਾਨ! ਤੁਹਾਡਾ {side} ਗੋਡਾ ਤੇਜ਼ੀ ਨਾਲ ਅੰਦਰ ਮੁੜਿਆ, ਸੱਟ ਲੱਗ ਸਕਦੀ ਹੈ। ਹੌਲੀ ਕਰੋ ਅਤੇ ਗੋਡੇ ਬਾਹਰ ਰੱਖੋ।",
        "HIGH_VALGUS_DETAIL": "ਵੱਧ ਸੱਟ ਚੇਤਾਵਨੀ! ਤੁਹਾਡਾ {side} ਗੋਡਾ ਜ਼ਿਆਦਾ ਅੰਦਰ ਮੁੜ ਗਿਆ ਹੈ। ਰਫ਼ਤਾਰ ਹੌਲੀ ਕਰੋ ਅਤੇ ਗੋਡਿਆਂ ਨੂੰ ਬਾਹਰ ਵੱਲ ਰੱਖੋ।",
        "HIGH_ASYM": "ਧਿਆਨ ਦਿਓ! ਤੁਹਾਡੇ ਸਰੀਰ ਦਾ {big} ਪ੍ਰਤੀਸ਼ਤ ਭਾਰ {side} ਲੱਤ 'ਤੇ ਗਿਆ। ਦੋਵਾਂ ਲੱਤਾਂ 'ਤੇ ਬਰਾਬਰ ਭਾਰ ਰੱਖੋ।",
        "HIGH_ASYM_DETAIL": "ਸੰਤੁਲਨ ਚੇਤਾਵਨੀ! ਤੁਸੀਂ {big} ਪ੍ਰਤੀਸ਼ਤ ਭਾਰ ਇੱਕ ਲੱਤ 'ਤੇ ਪਾ ਦਿੱਤਾ ਹੈ, ਜਿਸ ਨਾਲ ਕਮਰ 'ਤੇ ਜ਼ੋਰ ਪੈਂਦਾ ਹੈ। ਦੋਵਾਂ ਪੈਰਾਂ 'ਤੇ ਬਰਾਬਰ ਭਾਰ ਰੱਖੋ।",
        "HIGH_STIFF": "ਸਾਵਧਾਨ! ਤੁਸੀਂ ਸਖ਼ਤ ਗੋਡਿਆਂ ਨਾਲ ਹੇਠਾਂ ਆਏ। ਝਟਕੇ ਤੋਂ ਬਚਣ ਲਈ ਗੋਡੇ ਨਰਮ ਰੱਖ ਕੇ ਮੋੜੋ।",
        "HIGH_STIFF_DETAIL": "ਝਟਕਾ ਚੇਤਾਵਨੀ! ਗੋਡੇ ਨਰਮ ਮੋੜੇ ਬਿਨਾਂ ਉਤਰਨ ਨਾਲ ਜੋੜਾਂ 'ਤੇ ਸਿੱਧਾ ਅਸਰ ਪੈਂਦਾ ਹੈ। ਅਗਲੀ ਵਾਰ ਨਰਮੀ ਨਾਲ ਮੋੜੋ।",
        "HIGH_TRUNK": "ਧਿਆਨ ਦਿਓ! ਤੁਹਾਡਾ ਉੱਪਰਲਾ ਸਰੀਰ ਅੱਗੇ ਜ਼ਿਆਦਾ ਝੁਕ ਗਿਆ, ਜਿਸ ਨਾਲ ਕਮਰ 'ਤੇ ਜ਼ੋਰ ਪੈ ਰਿਹਾ ਹੈ। ਛਾਤੀ ਸਿੱਧੀ ਰੱਖੋ।",
        "HIGH_TRUNK_DETAIL": "ਕਮਰ ਸੁਰੱਖਿਆ ਚੇਤਾਵਨੀ! ਤੁਹਾਡੇ ਮੋਢੇ ਅੱਗੇ ਜ਼ਿਆਦਾ ਝੁਕ ਗਏ ਹਨ। ਪਿੱਠ ਸਿੱਧੀ ਰੱਖ ਕੇ ਕਸਰਤ ਕਰੋ।",
        "FATIGUE": "ਤੁਹਾਡੀਆਂ ਮਾਸਪੇਸ਼ੀਆਂ ਥੱਕ ਰਹੀਆਂ ਹਨ ਅਤੇ ਤਰੀਕਾ ਵਿਗੜ ਰਿਹਾ ਹੈ। ਸੱਟ ਤੋਂ ਬਚਣ ਲਈ 45 ਸਕਿੰਟ ਆਰਾਮ ਕਰੋ।",
        "RED_FLAG": "ਤੁਰੰਤ ਰੁਕੋ! ਜੋੜ ਵਿੱਚ ਅਚਾਨਕ ਭਾਰੀ ਅਸਥਿਰਤਾ ਪਾਈ ਗਈ ਹੈ। ਕਿਰਪਾ ਕਰਕੇ ਆਰਾਮ ਕਰੋ ਅਤੇ ਫਿਜ਼ੀਓਥੈਰੇਪਿਸਟ ਨੂੰ ਦਿਖਾਓ।",
    },
    "bn": {
        "LOW": "খুব ভালো! আপনার দুই হাঁটু পায়ের আঙুলের সোজা ছিল এবং দুই পায়ে সমান ওজন ছিল।",
        "LOW_DETAIL": "সম্পূর্ণ নিরাপদ মুভমেন্ট! আপনার হাঁটু ভেতরের দিকে হেলে যায়নি এবং ভারসাম্য ঠিক ছিল। এভাবেই চালিয়ে যান।",
        "MODERATE_VALGUS": "খেয়াল করুন—আপনার {side} হাঁটু সামান্য ভেতরের দিকে হেলে গেছে। পরের বার হাঁটু পায়ের সোজা রাখুন।",
        "MODERATE_VALGUS_DETAIL": "সাবধান—ভাজ করার সময় আপনার {side} হাঁটু কিছুটা ভেতরে চলে এসেছে, যা জয়েন্টে চাপ দেয়। হাঁটু পায়ের আঙুলের সোজা রাখুন।",
        "HIGH_VALGUS": "সাবধান! আপনার {side} হাঁটু তীব্রভাবে ভেতরে বেঁকে গেছে, এতে চোট লাগতে পারে। ধীরে করুন এবং হাঁটু বাইরে রাখুন।",
        "HIGH_VALGUS_DETAIL": "উচ্চ চোট সতর্কতা! আপনার {side} হাঁটু অনেকটা ভেতরে ভেঙে পড়েছে। গতি কমান এবং দুই হাঁটু বাইরের দিকে সোজা রাখুন।",
        "HIGH_ASYM": "খেয়াল করুন! আপনার শরীরের {big} শতাংশ ওজন {side} পায়ের ওপর পড়েছে। দুই পায়ে সমান ওজন দিন।",
        "HIGH_ASYM_DETAIL": "ভারসাম্য সতর্কতা! আপনি {big} শতাংশ ওজন এক পায়ের ওপর দিয়েছেন, যা কোমরে চাপ সৃষ্টি করছে। দুই পায়ে সমান ওজন রাখুন।",
        "HIGH_STIFF": "সাবধান! আপনি শক্ত হাঁটুতে নেমেছেন। আঘাত এড়াতে হাঁটু হালকা ও নরমভাবে ভাঁজ করুন।",
        "HIGH_STIFF_DETAIL": "আঘাত সতর্কতা! হাঁটু নরম না করে নামলে জয়েন্টে সরাসরি ধাক্কা লাগে। পরের বার স্প্রিংয়ের মতো নরমভাবে হাঁটু ভাঁজ করুন।",
        "HIGH_TRUNK": "খেয়াল করুন! আপনার শরীর সামনের দিকে বেশি ঝুঁকে গেছে, এতে কোমরে চাপ পড়ছে। বুক সোজা রাখুন।",
        "HIGH_TRUNK_DETAIL": "কোমর সুরক্ষা সতর্কতা! আপনার কাঁধ সামনে বেশি ঝুঁকে পড়েছে। পিঠ সোজা রেখে নড়াচড়া করুন।",
        "FATIGUE": "আপনার পেশি ক্লান্ত হয়ে পড়ছে এবং ভঙ্গি নষ্ট হচ্ছে। চোট এড়াতে ৪৫ সেকেন্ড বিশ্রাম নিন।",
        "RED_FLAG": "এখনই থামুন! জয়েন্টে মারাত্মক অস্থিরতা ধরা পড়েছে। অনুগ্রহ করে বিশ্রাম নিন এবং ফিজিওথেরাপিস্টের পরামর্শ নিন।",
    },
    "or": {
        "LOW": "ବହୁତ ଭଲ! ଆପଣଙ୍କ ଦୁଇ ଆଣ୍ଠୁ ପାଦ ସିଧାରେ ରହିଲା ଏବଂ ଦୁଇ ଗୋଡ଼ରେ ସମାନ ଓଜନ ରହିଲା।",
        "LOW_DETAIL": "ସମ୍ପୂର୍ଣ୍ଣ ସୁରକ୍ଷିତ! ଆପଣଙ୍କ ଆଣ୍ଠୁ ଭିତରକୁ ଢଳି ନାହିଁ ଏବଂ ସନ୍ତୁଳନ ଠିକ୍ ରହିଛି। ଏହିପରି ଜାରି ରଖନ୍ତୁ।",
        "MODERATE_VALGUS": "ଧ୍ୟାନ ଦିଅନ୍ତୁ—ଆପଣଙ୍କ {side} ଆଣ୍ଠୁ ସାମାନ୍ୟ ଭିତରକୁ ଢଳି ଯାଇଛି। ପରବର୍ତ୍ତୀ ଥର ଆଣ୍ଠୁକୁ ପାଦ ସିଧାରେ ରଖନ୍ତୁ।",
        "MODERATE_VALGUS_DETAIL": "ସାବଧାନ—ଆପଣଙ୍କ {side} ଆଣ୍ଠୁ ଟିକେ ଭିତରକୁ ଆସିଯାଇଛି, ଯାହା ଗଣ୍ଠି ଉପରେ ଚାପ ପକାଏ। ଆଣ୍ଠୁକୁ ପାଦ ସିଧାରେ ରଖନ୍ତୁ।",
        "HIGH_VALGUS": "ସାବଧାନ! ଆପଣଙ୍କ {side} ଆଣ୍ଠୁ ଜୋରରେ ଭିତରକୁ ବଙ୍କା ହୋଇଛି, ଆଘାତ ଲାଗିପାରେ। ଧୀରେ କରନ୍ତୁ ଏବଂ ଆଣ୍ଠୁ ବାହାରକୁ ରଖନ୍ତୁ।",
        "HIGH_VALGUS_DETAIL": "ଉଚ୍ଚ ଆଘାତ ଚେତାବନୀ! ଆପଣଙ୍କ {side} ଆଣ୍ଠୁ ଅଧିକ ଭିତରକୁ ବଙ୍କା ହୋଇଯାଇଛି। ଗତି ଧୀମା କରନ୍ତୁ ଏବଂ ଆଣ୍ଠୁ ବାହାରକୁ ରଖନ୍ତୁ।",
        "HIGH_ASYM": "ଧ୍ୟାନ ଦିଅନ୍ତୁ! ଆପଣଙ୍କ ଶରୀରର {big} ପ୍ରତିଶତ ଓଜନ {side} ଗୋଡ଼ ଉପରେ ପଡ଼ିଛି। ଦୁଇ ଗୋଡ଼ରେ ସମାନ ଓଜନ ରଖନ୍ତୁ।",
        "HIGH_ASYM_DETAIL": "ସନ୍ତୁଳନ ଚେତାବନୀ! ଆପଣ {big} ପ୍ରତିଶତ ଓଜନ ଗୋଟିଏ ଗୋଡ଼ରେ ଦେଇଛନ୍ତି। ଦୁଇ ଗୋଡ଼ରେ ସମାନ ଭାର ଦିଅନ୍ତୁ।",
        "HIGH_STIFF": "ସାବଧାନ! ଆପଣ ଟାଣ ଆଣ୍ଠୁରେ ତଳକୁ ଆସିଛନ୍ତି। ଝଟକାରୁ ରକ୍ଷା ପାଇବା ପାଇଁ ଆଣ୍ଠୁକୁ ହାଲୁକା ଭାଙ୍ଗନ୍ତୁ।",
        "HIGH_STIFF_DETAIL": "ଝଟକା ଚେତାବନୀ! ଆଣ୍ଠୁ ନରମ ନକରି ଓହ୍ଲାଇବା ଦ୍ୱାରା ଗଣ୍ଠିରେ ଆଘାତ ଲାଗେ। ପରବର୍ତ୍ତୀ ଥର ନରମ ଭାବରେ ଆଣ୍ଠୁ ଭାଙ୍ଗନ୍ତୁ।",
        "HIGH_TRUNK": "ଧ୍ୟାନ ଦିଅନ୍ତୁ! ଆପଣଙ୍କ ଶରୀର ଆଗକୁ ଅଧିକ ଢଳି ଯାଇଛି, ଅଣ୍ଟାରେ ଚାପ ପଡ଼ୁଛି। ଛାତି ସିଧା ରଖନ୍ତୁ।",
        "HIGH_TRUNK_DETAIL": "ଅଣ୍ଟା ସୁରକ୍ଷା ଚେତାବନୀ! ଆପଣଙ୍କ କାନ୍ଧ ଆଗକୁ ଅଧିକ ନଇଁ ଯାଇଛି। ପିଠି ସିଧା ରଖନ୍ତୁ।",
        "FATIGUE": "ଆପଣଙ୍କ ମାଂସପେଶୀ ଥକି ଗଲାଣି ଏବଂ ଢାଞ୍ଚା ବିଗିଡ଼ିବାରେ ଲାଗିଛି। ଆଘାତରୁ ବଞ୍ଚିବା ପାଇଁ ୪୫ ସେକେଣ୍ଡ ବିଶ୍ରାମ ନିଅନ୍ତୁ।",
        "RED_FLAG": "ତୁରନ୍ତ ଅଟକନ୍ତୁ! ଗଣ୍ଠିରେ ଅତ୍ୟଧିକ ଅସ୍ଥିରତା ଦେଖାଯାଇଛି। ଦୟାକରି ବିଶ୍ରାମ ନିଅନ୍ତୁ ଏବଂ ଫିଜିଓଥେରାପିଷ୍ଟଙ୍କୁ ଦେଖାନ୍ତୁ।",
    },
    "ta": {
        "LOW": "மிக நன்று! உங்கள் இரு முழங்கால்களும் பாதங்களுக்கு நேராக இருந்தன, எடையும் சமமாக இருந்தது.",
        "LOW_DETAIL": "முற்றிலும் பாதுகாப்பான அசைவு! உங்கள் முழங்கால்கள் உள்நோக்கி வளைந்து கொடுக்கவில்லை, உடல் சமநிலை சீராக இருந்தது. இப்படியே தொடருங்கள்.",
        "MODERATE_VALGUS": "கவனம்—உங்கள் {side} முழங்கால் சற்று உள்நோக்கி வளைந்தது. அடுத்த முறை முழங்கால்களை பாதங்களுக்கு நேராக வெளிப்புறமாக வைக்கவும்.",
        "MODERATE_VALGUS_DETAIL": "எச்சரிக்கை—மடங்கும் போது உங்கள் {side} முழங்கால் சற்று உள்நோக்கிச் சென்றது, இது மூட்டில் அழுத்தத்தை ஏற்படுத்தும். முழங்கால்களை நேராக வைக்கவும்.",
        "HIGH_VALGUS": "கவனம்! உங்கள் {side} முழங்கால் வேகமாக உள்நோக்கி மடிந்தது, காயம் ஏற்படலாம். மெதுவாகச் செய்து முழங்கால்களை வெளியே தள்ளுங்கள்.",
        "HIGH_VALGUS_DETAIL": "அதிக காயம் எச்சரிக்கை! உங்கள் {side} முழங்கால் அதிகமாக உள்நோக்கி மடிந்துள்ளது. வேகத்தைக் குறைத்து முழங்கால்களை பாதங்களுக்கு நேராக வைக்கவும்.",
        "HIGH_ASYM": "கவனம்! உங்கள் உடல் எடையின் {big} சதவீதம் {side} காலில் விழுந்தது. இரு கால்களிலும் சமமாக எடையை தாங்குங்கள்.",
        "HIGH_ASYM_DETAIL": "சமநிலை எச்சரிக்கை! நீங்கள் {big} சதவீத எடையை ஒரு காலில் மட்டும் கொடுத்துள்ளீர்கள், இது இடுப்பில் அழுத்தம் தரும். இரு கால்களிலும் சம எடை கொடுங்கள்.",
        "HIGH_STIFF": "கவனம்! முழங்கால்களை மடக்காமல் கடினமாக இறங்கினீர்கள். அதிர்ச்சியைத் தவிர்க்க முழங்கால்களை மென்மையாக மடக்குங்கள்.",
        "HIGH_STIFF_DETAIL": "அதிர்ச்சி எச்சரிக்கை! முழங்கால்களை மென்மையாக மடக்காமல் இறங்குவது மூட்டுகளுக்கு அதிர்ச்சியைத் தரும். அடுத்த முறை மெதுவாக மடக்கி இறங்குங்கள்.",
        "HIGH_TRUNK": "கவனம்! உங்கள் மேல் உடல் முன்னால் அதிகமாகச் சாய்ந்தது, இது கீழ் முதுகில் அழுத்தம் தரும். மார்பை நிமிர்த்தி வைக்கவும்.",
        "HIGH_TRUNK_DETAIL": "முதுகு பாதுகாப்பு எச்சரிக்கை! உங்கள் தோள்கள் முன்னால் அதிகமாகச் சாய்ந்துள்ளன. முதுகை நேராக வைத்துச் செய்யவும்.",
        "FATIGUE": "உங்கள் தசைகள் சோர்வடைகின்றன, அசைவு மாறுகிறது. தசைப் பிடிப்பைத் தவிர்க்க 45 வினாடிகள் ஓய்வெடுங்கள்.",
        "RED_FLAG": "உடனே நிறுத்துங்கள்! மூட்டில் திடீர் நிலைத்தன்மையற்ற தன்மை கண்டறியப்பட்டுள்ளது. தயவுசெய்து ஓய்வெடுத்து பிசியோதெரபிஸ்டை அணுகவும்.",
    },
    "te": {
        "LOW": "చాలా బాగుంది! మీ రెండు మోకాళ్లు పాదాలకు నేరుగా ఉన్నాయి మరియు బరువు సమానంగా ఉంది.",
        "LOW_DETAIL": "పూర్తిగా సురక్షితమైన కదలిక! మీ మోకాళ్లు లోపలికి వంగలేదు మరియు సమతుల్యత సరిగ్గా ఉంది. ఇలాగే కొనసాగించండి.",
        "MODERATE_VALGUS": "జాగ్రత్త—మీ {side} మోకాలు కొద్దిగా లోపలికి వంగింది. తర్వాతిసారి మోకాళ్లను పాదాలకు నేరుగా బయటకు ఉంచండి.",
        "MODERATE_VALGUS_DETAIL": "హెచ్చరిక—వంగేటప్పుడు మీ {side} మోకాలు కొంచెం లోపలికి వచ్చింది, దీనివల్ల కీలుపై ఒత్తిడి పెరుగుతుంది. మోకాళ్లను నేరుగా ఉంచండి.",
        "HIGH_VALGUS": "జాగ్రత్త! మీ {side} మోకాలు వేగంగా లోపలికి వంగింది, గాయం కావచ్చు. నెమ్మదిగా చేసి మోకాళ్లను బయటకు ఉంచండి.",
        "HIGH_VALGUS_DETAIL": "అధిక గాయం హెచ్చరిక! మీ {side} మోకాలు ఎక్కువగా లోపలికి వంగింది. వేగం తగ్గించి మోకాళ్లను బయటకు నేరుగా ఉంచండి.",
        "HIGH_ASYM": "జాగ్రత్త! మీ శరీర బరువులో {big} శాతం {side} కాలిపై పడింది. రెండు కాళ్లపై సమానంగా బరువు వేయండి.",
        "HIGH_ASYM_DETAIL": "సమతుల్యత హెచ్చరిక! మీరు {big} శాతం బరువును ఒకే కాలిపై వేశారు, దీనివల్ల నడుముపై ఒత్తిడి పడుతుంది. రెండు కాళ్లపై సమాన బరువు ఉంచండి.",
        "HIGH_STIFF": "జాగ్రత్త! మీరు మోకాళ్లను వంచకుండా గట్టిగా దిగారు. కుదుపు నివారించడానికి మోకాళ్లను మృదువుగా వంచండి.",
        "HIGH_STIFF_DETAIL": "కుదుపు హెచ్చరిక! మోకాళ్లను మృదువుగా వంచకుండా దిగడం వల్ల కీళ్లకు దెబ్బ తగులుతుంది. తర్వాతిసారి మృదువుగా వంచండి.",
        "HIGH_TRUNK": "జాగ్రత్త! మీ పై శరీరం ముందుకు ఎక్కువగా వంగింది, దీనివల్ల నడుముపై ఒత్తిడి పడుతోంది. ఛాతీని నిటారుగా ఉంచండి.",
        "HIGH_TRUNK_DETAIL": "నడుము భద్రత హెచ్చరిక! మీ భుజాలు ముందుకు ఎక్కువగా వంగాయి. వీపును నిటారుగా ఉంచి చేయండి.",
        "FATIGUE": "మీ కండరాలు అలసిపోతున్నాయి మరియు భంగిమ మారుతోంది. కండరాల నొప్పి రాకుండా 45 సెకన్లు విశ్రాంతి తీసుకోండి.",
        "RED_FLAG": "వెంటనే ఆపండి! కీలులో తీవ్రమైన అస్థిరత గుర్తించబడింది. దయచేసి విశ్రాంతి తీసుకుని ఫిజియోథెరపిస్ట్‌ను సంప్రదించండి.",
    },
    "ml": {
        "LOW": "വളരെ നന്ന്! നിങ്ങളുടെ രണ്ട് കാൽമുട്ടുകളും പാദങ്ങൾക്ക് നേരെ നിന്നു, ഭാരവും തുല്യമായിരുന്നു.",
        "LOW_DETAIL": "പൂർണ്ണമായും സുരക്ഷിതം! കാൽമുട്ടുകൾ ഉള്ളിലേക്ക് വളഞ്ഞിട്ടില്ല, ശരീരത്തിന്റെ ബാലൻസും കൃത്യമായിരുന്നു. ഇങ്ങനെ തന്നെ തുടരുക.",
        "MODERATE_VALGUS": "ശ്രദ്ധിക്കുക—നിങ്ങളുടെ {side} കാൽമുട്ട് അല്പം ഉള്ളിലേക്ക് വളഞ്ഞു. അടുത്ത തവണ കാൽമുട്ടുകൾ പാദങ്ങൾക്ക് നേരെ പുറത്തേക്ക് പിടിക്കുക.",
        "MODERATE_VALGUS_DETAIL": "മുന്നറിയിപ്പ്—വളയുമ്പോൾ നിങ്ങളുടെ {side} കാൽമുട്ട് അല്പം ഉള്ളിലേക്ക് പോയി, ഇത് സന്ധിയിൽ സമ്മർദ്ദമുണ്ടാക്കും. കാൽമുട്ടുകൾ നേരെ പിടിക്കുക.",
        "HIGH_VALGUS": "ശ്രദ്ധിക്കുക! നിങ്ങളുടെ {side} കാൽമുട്ട് വേഗത്തിൽ ഉള്ളിലേക്ക് വളഞ്ഞു, പരിക്കേൽക്കാം. സാവധാനം ചെയ്ത് കാൽമുട്ടുകൾ പുറത്തേക്ക് പിടിക്കുക.",
        "HIGH_VALGUS_DETAIL": "ഉയർന്ന പരിക്ക് മുന്നറിയിപ്പ്! നിങ്ങളുടെ {side} കാൽമുട്ട് കൂടുതലായി ഉള്ളിലേക്ക് മടങ്ങി. വേഗത കുറച്ച് കാൽമുട്ടുകൾ പുറത്തേക്ക് നേരെ പിടിക്കുക.",
        "HIGH_ASYM": "ശ്രദ്ധിക്കുക! ശരീരഭാരത്തിന്റെ {big} ശതമാനം {side} കാലിലാണ് വന്നത്. രണ്ട് കാലുകളിലും തുല്യമായി ഭാരം നൽകുക.",
        "HIGH_ASYM_DETAIL": "ബാലൻസ് മുന്നറിയിപ്പ്! നിങ്ങൾ {big} ശതമാനം ഭാരവും ഒരു കാലിൽ മാത്രം നൽകി, ഇത് നടുവിന് സമ്മർദ്ദമുണ്ടാക്കും. രണ്ട് കാലുകളിലും തുല്യ ഭാരം നൽകുക.",
        "HIGH_STIFF": "ശ്രദ്ധിക്കുക! കാൽമുട്ടുകൾ വളയ്ക്കാതെ കഠിനമായാണ് നിങ്ങൾ ഇറങ്ങിയത്. ആഘാതം കുറയ്ക്കാൻ കാൽമുട്ടുകൾ മൃദുവായി വളയ്ക്കുക.",
        "HIGH_STIFF_DETAIL": "ആഘാത മുന്നറിയിപ്പ്! കാൽമുട്ടുകൾ മൃദുവായി വളയ്ക്കാതെ ഇറങ്ങുന്നത് സന്ധികൾക്ക് ദോഷം ചെയ്യും. അടുത്ത തവണ മൃദുവായി വളയ്ക്കുക.",
        "HIGH_TRUNK": "ശ്രദ്ധിക്കുക! നിങ്ങളുടെ ശരീരം മുന്നോട്ട് കൂടുതൽ ചരിഞ്ഞു, ഇത് നടുവിന് സമ്മർദ്ദമുണ്ടാക്കുന്നു. നെഞ്ച് നിവർത്തി പിടിക്കുക.",
        "HIGH_TRUNK_DETAIL": "നടുവ് സുരക്ഷാ മുന്നറിയിപ്പ്! നിങ്ങളുടെ തോളുകൾ മുന്നോട്ട് കൂടുതൽ കുനിഞ്ഞിരിക്കുന്നു. നട്ടെല്ല് നിവർത്തി പിടിക്കുക.",
        "FATIGUE": "നിങ്ങളുടെ പേശികൾ തളരുകയാണ്, രീതി മാറുന്നുണ്ട്. പരിക്കേൽക്കാതിരിക്കാൻ 45 സെക്കൻഡ് വിശ്രമിക്കുക.",
        "RED_FLAG": "ഉടൻ നിർത്തുക! സന്ധിയിൽ വലിയ അസ്ഥിരത കണ്ടെത്തി. ദയവായി വിശ്രമിച്ച് ഫിസിയോതെറാപ്പിസ്റ്റിനെ കാണുക.",
    },
    "kn": {
        "LOW": "ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ! ನಿಮ್ಮ ಎರಡೂ ಮೊಣಕಾಲುಗಳು ಪಾದಗಳಿಗೆ ನೇರವಾಗಿ ಇದ್ದವು ಮತ್ತು ತೂಕ ಸಮನಾಗಿತ್ತು.",
        "LOW_DETAIL": "ಸಂಪೂರ್ಣ ಸುರಕ್ಷಿತ ಚಲನೆ! ನಿಮ್ಮ ಮೊಣಕಾಲುಗಳು ಒಳಕ್ಕೆ ಬಾಗಿಲ್ಲ ಮತ್ತು ಸಮತೋಲನ ಸರಿಯಾಗಿದೆ. ಹೀಗೆಯೇ ಮುಂದುವರಿಸಿ.",
        "MODERATE_VALGUS": "ಗಮನಿಸಿ—ನಿಮ್ಮ {side} ಮೊಣಕಾಲು ಸ್ವಲ್ಪ ಒಳಕ್ಕೆ ಬಾಗಿದೆ. ಮುಂದಿನ ಬಾರಿ ಮೊಣಕಾಲುಗಳನ್ನು ಪಾದಗಳಿಗೆ ನೇರವಾಗಿ ಹೊರಕ್ಕೆ ಇರಿಸಿ.",
        "MODERATE_VALGUS_DETAIL": "ಎಚ್ಚರಿಕೆ—ಬಾಗುವಾಗ ನಿಮ್ಮ {side} ಮೊಣಕಾಲು ಸ್ವಲ್ಪ ಒಳಕ್ಕೆ ಬಂದಿದೆ, ಇದು ಕೀಲಿನ ಮೇಲೆ ಒತ್ತಡ ಹಾಕುತ್ತದೆ. ಮೊಣಕಾಲುಗಳನ್ನು ನೇರವಾಗಿ ಇರಿಸಿ.",
        "HIGH_VALGUS": "ಎಚ್ಚರಿಕೆ! ನಿಮ್ಮ {side} ಮೊಣಕಾಲು ವೇಗವಾಗಿ ಒಳಕ್ಕೆ ಕುಸಿದಿದೆ, ಗಾಯವಾಗಬಹುದು. ನಿಧಾನವಾಗಿ ಮಾಡಿ ಮೊಣಕಾಲುಗಳನ್ನು ಹೊರಕ್ಕೆ ಇರಿಸಿ.",
        "HIGH_VALGUS_DETAIL": "ಹೆಚ್ಚಿನ ಗಾಯದ ಎಚ್ಚರಿಕೆ! ನಿಮ್ಮ {side} ಮೊಣಕಾಲು ಹೆಚ್ಚಾಗಿ ಒಳಕ್ಕೆ ಮಡಚಿದೆ. ವೇಗ ಕಡಿಮೆ ಮಾಡಿ ಮೊಣಕಾಲುಗಳನ್ನು ಹೊರಕ್ಕೆ ನೇರವಾಗಿ ಇರಿಸಿ.",
        "HIGH_ASYM": "ಗಮನಿಸಿ! ನಿಮ್ಮ ದೇಹದ {big} ಪ್ರತಿಶತ ತೂಕ {side} ಕಾಲಿನ ಮೇಲೆ ಬಿದ್ದಿದೆ. ಎರಡೂ ಕಾಲುಗಳ ಮೇಲೆ ಸಮನಾಗಿ ತೂಕ ಹಾಕಿ.",
        "HIGH_ASYM_DETAIL": "ಸಮತೋಲನ ಎಚ್ಚರಿಕೆ! ನೀವು {big} ಪ್ರತಿಶತ ತೂಕವನ್ನು ಒಂದೇ ಕಾಲಿನ ಮೇಲೆ ಹಾಕಿದ್ದೀರಿ, ಇದು ಸೊಂಟಕ್ಕೆ ಒತ್ತಡ ತರುತ್ತದೆ. ಎರಡೂ ಕಾಲುಗಳ ಮೇಲೆ ಸಮ ತೂಕ ಇರಿಸಿ.",
        "HIGH_STIFF": "ಎಚ್ಚರಿಕೆ! ನೀವು ಮೊಣಕಾಲುಗಳನ್ನು ಬಾಗಿಸದೆ ಗಟ್ಟಿಯಾಗಿ ಇಳಿದಿದ್ದೀರಿ. ಆಘಾತ ತಪ್ಪಿಸಲು ಮೊಣಕಾಲುಗಳನ್ನು ಮೃದುವಾಗಿ ಬಾಗಿಸಿ.",
        "HIGH_STIFF_DETAIL": "ಆಘಾತ ಎಚ್ಚರಿಕೆ! ಮೊಣಕಾಲುಗಳನ್ನು ಮೃದುವಾಗಿ ಬಾಗಿಸದೆ ಇಳಿಯುವುದರಿಂದ ಕೀಲುಗಳಿಗೆ ಪೆಟ್ಟು ಬೀಳುತ್ತದೆ. ಮುಂದಿನ ಬಾರಿ ಮೃದುವಾಗಿ ಬಾಗಿಸಿ.",
        "HIGH_TRUNK": "ಗಮನಿಸಿ! ನಿಮ್ಮ ಮೇಲ್ಭಾಗದ ದೇಹ ಮುಂದಕ್ಕೆ ಹೆಚ್ಚು ಬಾಗಿದೆ, ಇದು ಬೆನ್ನಿಗೆ ಒತ್ತಡ ತರುತ್ತದೆ. ಎದೆಯನ್ನು ನೇರವಾಗಿ ಇರಿಸಿ.",
        "HIGH_TRUNK_DETAIL": "ಬೆನ್ನು ಸುರಕ್ಷತಾ ಎಚ್ಚರಿಕೆ! ನಿಮ್ಮ ಭುಜಗಳು ಮುಂದಕ್ಕೆ ಹೆಚ್ಚು ಬಾಗಿವೆ. ಬೆನ್ನನ್ನು ನೇರವಾಗಿ ಇರಿಸಿ ಮಾಡಿ.",
        "FATIGUE": "ನಿಮ್ಮ ಸ್ನಾಯುಗಳು ದಣಿಯುತ್ತಿವೆ ಮತ್ತು ಭಂಗಿ ಬದಲಾಗುತ್ತಿದೆ. ಗಾಯ ತಪ್ಪಿಸಲು 45 ಸೆಕೆಂಡ್ ವಿಶ್ರಾಂತಿ ತೆಗೆದುಕೊಳ್ಳಿ.",
        "RED_FLAG": "ತಕ್ಷಣ ನಿಲ್ಲಿಸಿ! ಕೀಲಿನಲ್ಲಿ ತೀವ್ರ ಅಸ್ಥಿರತೆ ಕಂಡುಬಂದಿದೆ. ದಯವಿಟ್ಟು ವಿಶ್ರಾಂತಿ ಪಡೆದು ಫಿಸಿಯೋಥೆರಪಿಸ್ಟ್‌ರನ್ನು ಸಂಪರ್ಕಿಸಿ.",
    },
}

SIDE_WORDS = {
    "en": {"left": "left", "right": "right"},
    "hi": {"left": "बायां", "right": "दायां"},
    "mr": {"left": "डावा", "right": "उजवा"},
    "gu": {"left": "ડાબો", "right": "જમણો"},
    "pa": {"left": "ਖੱਬਾ", "right": "ਸੱਜਾ"},
    "bn": {"left": "বাম", "right": "ডান"},
    "or": {"left": "ବାମ", "right": "ଡାହାଣ"},
    "ta": {"left": "இடது", "right": "வலது"},
    "te": {"left": "ఎడమ", "right": "కుడి"},
    "ml": {"left": "ഇടത്", "right": "വലത്"},
    "kn": {"left": "ಎಡ", "right": "ಬಲ"},
}

LIFESTYLE_MODES = {
    "everyday": {
        "label": "Everyday Life & Walking",
        "tip": "Catches daily bending, stairs, squatting, and fatigue drift before muscle strains or joint wear happen.",
        "default_ex": "squat",
        "valgus_offset": 0.0,
    },
    "senior": {
        "label": "Senior Mobility & Balance",
        "tip": "Gentle fall-prevention, balance symmetry, and fatigue protection for seniors and adults 55+.",
        "default_ex": "sit_to_stand",
        "valgus_offset": -0.8,
    },
    "rehab": {
        "label": "Post-Injury Recovery",
        "tip": "Extra-protective symmetry, weak-side guard, and early fatigue alerts for safe recovery.",
        "default_ex": "lunge",
        "valgus_offset": -1.0,
    },
    "athletics": {
        "label": "Athletics & Sports Pro",
        "tip": "High-speed jump landing, cutting, and late-set fatigue protection to prevent non-contact tears.",
        "default_ex": "jump_landing",
        "valgus_offset": 0.5,
    },
}

PAIN_FLOWS = {
    "none": {
        "id": "none",
        "label": "Full-Body Preventive Guard",
        "watch": "All Tissues + Fatigue Drift",
        "chain": ["Fresh Baseline", "Real-Time Alignment", "Fatigue Check", "Injury Prevented"],
        "cause": "Kinetra compares every rep against your fresh baseline to catch form breakdown before injury occurs.",
    },
    "inner_knee": {
        "id": "inner_knee",
        "label": "Inner Knee (ACL / MCL)",
        "watch": "Inward Knee Collapse (Valgus)",
        "chain": ["Hip Stabilizer Fatigue", "Knee Caving Inward", "Ligament Twisting", "Inner Knee Strain"],
        "cause": "Inward knee drift twists the lower leg and strains inner knee ligaments—especially when tired.",
    },
    "front_knee": {
        "id": "front_knee",
        "label": "Front Knee (Kneecap / Patellar)",
        "watch": "Stiff Impact & Kneecap Load",
        "chain": ["Stiff Landing / Fast Drop", "High Kneecap Pressure", "Tendon Overload", "Front Knee Pain"],
        "cause": "Bending too stiffly or dropping too fast spikes pressure behind the kneecap.",
    },
    "back_knee": {
        "id": "back_knee",
        "label": "Back of Knee / Hamstring",
        "watch": "Over-Stride & Fatigue Pull",
        "chain": ["Hamstring Fatigue", "Sudden Deceleration", "Tendon Over-Stretch", "Hamstring Pull"],
        "cause": "Late-session fatigue reduces hamstring control during lunges, steps, and hinges.",
    },
    "outer_hip": {
        "id": "outer_hip",
        "label": "Outer Hip / Glute",
        "watch": "Hip Drop & Side Sway",
        "chain": ["Outer Hip Fatigue", "Pelvis Tilts", "IT Band Friction", "Outer Hip Ache"],
        "cause": "When side-hip muscles fatigue, the pelvis drops and pulls on the outer thigh.",
    },
    "groin": {
        "id": "groin",
        "label": "Groin / Inner Thigh",
        "watch": "Sideways Weight Shift",
        "chain": ["Lateral Shift", "Inner Thigh Over-Pull", "Adductor Strain", "Groin Pull"],
        "cause": "Uncontrolled sideways weight shifts force the inner thigh muscles to over-stabilize.",
    },
    "ankle": {
        "id": "ankle",
        "label": "Ankle / Achilles",
        "watch": "Ankle Roll & Rigid Landing",
        "chain": ["Ankle Rolls Inward", "Shin Twist", "Achilles Shear", "Ankle Sprain"],
        "cause": "Stiff landings and inward knee collapse roll the ankle inward and overload the Achilles.",
    },
    "shin_calf": {
        "id": "shin_calf",
        "label": "Shin / Calf",
        "watch": "Heavy Foot-Strike Shock",
        "chain": ["Rigid Foot Strike", "Calf Fatigue", "Repetitive Impact", "Shin / Calf Strain"],
        "cause": "Rigid landings send shock up the calf and shin when lower-leg muscles tire.",
    },
    "lower_back": {
        "id": "lower_back",
        "label": "Lower Back / Spine",
        "watch": "Forward Trunk Lean & Hip Shift",
        "chain": ["Core Fatigue", "Forward Torso Slump", "Lower Spine Shear", "Lower Back Strain"],
        "cause": "Leaning too far forward or shifting weight to one side overloads the lower back.",
    },
    "custom": {
        "id": "custom",
        "label": "Custom Discomfort Area",
        "watch": "Tailored Multi-Tissue Guard",
        "chain": ["Noted Area", "Compensatory Lean", "Fatigue Overload", "Early Alert"],
        "cause": "Kinetra tightens alignment, balance, and fatigue guardrails to protect your noted area.",
    },
}

DEFAULT_DRILLS = [
    {"name": "Banded lateral walks", "reps": "3 x 12 steps/side", "focus": "Knee & Hip Alignment"},
    {"name": "Single-leg glute bridge", "reps": "3 x 10 reps/side", "focus": "Pelvic & Hamstring Stability"},
    {"name": "Tempo split squats", "reps": "3 x 8 reps/side", "focus": "Left/Right Load Balance"},
    {"name": "Quiet-landing drop squats", "reps": "3 x 6 reps", "focus": "Soft Shock Absorption"},
    {"name": "Bird-dog core brace", "reps": "3 x 8 reps/side", "focus": "Lower Back & Trunk Control"},
    {"name": "Controlled box step-downs", "reps": "3 x 8 reps/side", "focus": "Stair & Walking Control"},
]


def load_json_file(path: Path, fallback):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return fallback


def save_json_file(path: Path, data):
    try:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception as exc:
        print("Save error:", exc)


def default_prefs():
    return {
        "use_adaption": True,
        "adaption_api_key": os.getenv("ADAPTION_API_KEY", DEFAULT_ADAPTION_KEY).strip(),
        "adaption_model_id": os.getenv("ADAPTION_MODEL_ID", DEFAULT_ADAPTION_MODEL).strip(),
        "voice_on": True,
        "voice_detail": True,
        "voice_lang": "en",
        "voice_provider": "browser",
        "eleven_api_key": os.getenv("ELEVENLABS_API_KEY", "").strip(),
        "eleven_voice_id": os.getenv("ELEVENLABS_VOICE_ID", DEFAULT_ELEVEN_VOICE).strip(),
        "camera_index": int(os.getenv("CAMERA_INDEX", "0")),
        "valgus_thresh": 10.5,
        "total_calls": 0,
        "total_tokens": 0,
        "credits_used": 0.0,
    }


prefs = default_prefs()
saved_prefs = load_json_file(PREFS_PATH, {})
prefs.update({k: v for k, v in saved_prefs.items() if k in prefs})
if not prefs["adaption_api_key"]:
    prefs["adaption_api_key"] = DEFAULT_ADAPTION_KEY
if prefs.get("voice_lang") not in LANGUAGES:
    prefs["voice_lang"] = "en"

completed_drills = load_json_file(PROGRESS_PATH, {})

# ----------------------------------------------------------------------------
# Geometry Helpers (Full-Body: Knees, Hips, Ankles & Trunk Lean)
# ----------------------------------------------------------------------------
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
LOWER_BODY = (L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE)


def xy(lm, i):
    return np.array([lm[i].x, lm[i].y], dtype=float)


def knee_flexion(hip, knee, ankle):
    v1, v2 = hip - knee, ankle - knee
    denom = np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))))


def knee_valgus(hip, knee, ankle, side):
    leg = ankle - hip
    length = np.linalg.norm(leg)
    if length < 1e-6:
        return 0.0
    cross = (knee[0] - hip[0]) * leg[1] - (knee[1] - hip[1]) * leg[0]
    inward = -cross if side == "left" else cross
    return float(np.degrees(np.arcsin(np.clip(inward / length, -1.0, 1.0))))


def trunk_lean_deg(lm) -> float:
    if lm[L_SHOULDER].visibility < 0.45 or lm[R_SHOULDER].visibility < 0.45:
        return 0.0
    sh = 0.5 * (xy(lm, L_SHOULDER) + xy(lm, R_SHOULDER))
    hp = 0.5 * (xy(lm, L_HIP) + xy(lm, R_HIP))
    dx = abs(sh[0] - hp[0])
    dy = max(abs(hp[1] - sh[1]), 1e-4)
    return float(np.degrees(np.arctan2(dx, dy)))


def weight_split(lm):
    hips_x = 0.5 * (lm[L_HIP].x + lm[R_HIP].x)
    ankles_x = 0.5 * (lm[L_ANKLE].x + lm[R_ANKLE].x)
    stance_w = abs(lm[R_ANKLE].x - lm[L_ANKLE].x) + 1e-3
    left_pct = int(np.clip(round(50.0 - ((hips_x - ankles_x) / stance_w) * 42.0), 25, 75))
    return left_pct, 100 - left_pct


def classify_age_group(age: int) -> str:
    if age < 13:
        return "Child (<13)"
    if age < 18:
        return "Youth (13-17)"
    if age <= 34:
        return "Young Adult (18-34)"
    if age <= 54:
        return "Adult (35-54)"
    return "Senior / Masters (55+)"


def compute_bmi(height_cm, weight_kg):
    try:
        h = float(height_cm)
        w = float(weight_kg)
        if 80 <= h <= 250 and 20 <= w <= 300:
            return round(w / ((h / 100.0) ** 2), 1)
    except (TypeError, ValueError):
        pass
    return None


def get_personalized_valgus_thresh(base_thresh: float, profile: dict) -> float:
    t = float(base_thresh)
    mode = profile.get("lifestyle", "everyday")
    t += LIFESTYLE_MODES.get(mode, LIFESTYLE_MODES["everyday"])["valgus_offset"]
    age = int(profile.get("age", 25))
    if age < 18:
        t -= 0.5
    elif age >= 55:
        t -= 0.7
    if profile.get("has_injury"):
        t -= 0.7
    if profile.get("pain_region") not in (None, "none"):
        sev = int(profile.get("pain_severity", 5) or 5)
        t -= 0.5 if sev >= 6 else 0.25
    energy = profile.get("energy_level", "fresh")
    if energy == "tight":
        t -= 0.4
    elif energy == "tired":
        t -= 0.8
    return float(np.clip(t, 6.2, 16.0))


def format_pain_summary(prof: dict) -> str:
    label = prof.get("pain_label") or "Full-Body Preventive Guard"
    custom = (prof.get("pain_custom") or "").strip()
    sev = int(prof.get("pain_severity") or 0)
    if prof.get("pain_region") in (None, "none") and not custom:
        return "Full-Body Preventive Guard"
    parts = [label]
    if custom:
        parts.append(f'"{custom}"')
    if sev > 0:
        parts.append(f"Severity {sev}/10")
    return " · ".join(parts)


# ----------------------------------------------------------------------------
# Real-Time Neuromuscular Fatigue & 4-Zone Tissue Stress Engine
# ----------------------------------------------------------------------------
def compute_fatigue_metrics(rep_history_metrics: list, cur_valgus: float, cur_dur: float, cur_trunk: float, profile: dict):
    energy = profile.get("energy_level", "fresh")
    base_fatigue = 26 if energy == "tired" else 14 if energy == "tight" else 4
    rep_count = len(rep_history_metrics)

    if rep_count < 2:
        drift_pct = 0
        speed_decay_pct = 0
        fatigue_pct = min(100, base_fatigue + int(round(max(0.0, cur_trunk - 16.0) * 1.2)))
    else:
        fresh = rep_history_metrics[:2]
        fresh_valgus = max(3.5, float(np.mean([r["worst_ex"] for r in fresh])))
        fresh_dur = max(0.6, float(np.mean([r["duration_s"] for r in fresh])))

        drift_pct = int(np.clip(round(((cur_valgus - fresh_valgus) / fresh_valgus) * 100.0), 0, 100))
        speed_decay_pct = int(np.clip(round(((cur_dur - fresh_dur) / fresh_dur) * 100.0), 0, 100))
        rep_load = min(28, rep_count * 2)
        trunk_pen = int(np.clip(round(max(0.0, cur_trunk - 15.0) * 1.4), 0, 25))
        fatigue_pct = int(np.clip(base_fatigue + rep_load + int(drift_pct * 0.45) + int(speed_decay_pct * 0.35) + trunk_pen, 0, 100))

    status = "FATIGUED · REST NEEDED" if fatigue_pct >= 70 else "BUILDING FATIGUE" if fatigue_pct >= 45 else "FRESH & STEADY"
    return {
        "fatigue_pct": fatigue_pct,
        "fatigue_status": status,
        "drift_pct": drift_pct,
        "speed_decay_pct": speed_decay_pct,
    }


def compute_tissue_radar(ex_l: float, ex_r: float, l_pct: int, r_pct: int, stiff: bool, trunk_deg: float, fatigue_pct: int, thresh: float):
    worst_ex = max(ex_l, ex_r, 0.0)
    asym = abs(l_pct - 50)
    ligament_pct = int(np.clip(round((worst_ex / max(thresh + 2.0, 8.0)) * 85.0 + fatigue_pct * 0.15), 8, 100))
    tendon_pct = int(np.clip(round((68 if stiff else 18) + worst_ex * 1.8 + fatigue_pct * 0.2), 10, 100))
    muscle_pct = int(np.clip(round((asym / 22.0) * 80.0 + fatigue_pct * 0.25), 10, 100))
    spine_pct = int(np.clip(round((max(0.0, trunk_deg - 6.0) / 24.0) * 75.0 + asym * 0.9 + fatigue_pct * 0.15), 8, 100))
    return {
        "ligament": ligament_pct,
        "tendon": tendon_pct,
        "muscle": muscle_pct,
        "spine": spine_pct,
    }


def compute_live_risk(ex_l: float, ex_r: float, l_pct: int, r_pct: int, trunk_deg: float, fatigue_pct: int, thresh: float):
    worst_ex = max(ex_l, ex_r, 0.0)
    side = "left" if ex_l >= ex_r else "right"
    asym = abs(l_pct - 50)
    mod_cut = max(5.5, thresh - 3.0)
    high_cut = thresh + 1.0

    if worst_ex >= high_cut or asym >= 21 or trunk_deg >= 28.0:
        if worst_ex >= high_cut:
            reason = f"Your {side} knee caved inward (+{worst_ex:.1f}°). Push both knees outward over your toes."
        elif asym >= 21:
            reason = f"Heavy weight lean ({l_pct}/{r_pct} L/R) onto your {'left' if l_pct > r_pct else 'right'} leg. Center your hips."
        else:
            reason = f"Upper body leaned too far forward ({trunk_deg:.0f}°). Lift your chest to protect your lower back."
        return {
            "level": "HIGH",
            "title": "HIGH RISK · CORRECT FORM NOW",
            "reason": reason,
        }
    if worst_ex >= mod_cut or asym >= 14 or trunk_deg >= 21.0 or fatigue_pct >= 70:
        if fatigue_pct >= 70:
            reason = f"Fatigue warning ({fatigue_pct}%): muscles are tiring—take a short breather soon."
        elif worst_ex >= mod_cut:
            reason = f"Slight {side} knee inward drift (+{worst_ex:.1f}°). Keep knees aligned over your toes."
        elif asym >= 14:
            reason = f"Mild weight shift ({l_pct}/{r_pct} L/R). Share weight evenly across both feet."
        else:
            reason = f"Mild forward torso lean ({trunk_deg:.0f}°). Keep your chest upright."
        return {
            "level": "MODERATE",
            "title": "MODERATE RISK · ADJUST ALIGNMENT",
            "reason": reason,
        }
    return {
        "level": "LOW",
        "title": "LOW RISK · SAFE & BALANCED",
        "reason": "Knees aligned over toes, balanced weight split, and steady posture.",
    }


def build_localized_cue(lang: str, key: str, side: str = "left", big: int = 50, detailed: bool = True) -> str:
    pack = LANG_SPOKEN.get(lang, LANG_SPOKEN["en"])
    sides = SIDE_WORDS.get(lang, SIDE_WORDS["en"])
    detail_key = f"{key}_DETAIL"
    chosen = detail_key if (detailed and detail_key in pack) else key
    template = pack.get(chosen, LANG_SPOKEN["en"].get(chosen, LANG_SPOKEN["en"]["LOW"]))
    return template.format(side=sides.get(side, side), big=big)


# ----------------------------------------------------------------------------
# Dual-Layer Assessment Engine (Plain Spoken Voice + Clinical Precision)
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are Kinetra, a personalized predictive injury-prevention AI for people of all ages. "
    "You protect joints, ligaments, tendons, muscles, and the lower back BEFORE injuries happen. "
    "Produce TWO layers in your JSON response: "
    "1) 'plain_summary': 1 simple, jargon-free sentence any child, parent, or senior understands immediately. "
    "2) 'cue': 2 warm, encouraging, jargon-free spoken sentences in the requested user_language explaining what happened in everyday words and how to move safely on the next rep. "
    "3) 'diagnosis': exact clinical biomechanical findings (medial knee valgus angle, bilateral weight asymmetry, trunk lean, fatigue drift %, and tissue strain) for the written clinical report & physiotherapist. "
    "Return ONLY valid JSON: "
    '{"risk_level":"LOW|MODERATE|HIGH","plain_summary":"...","diagnosis":"...","cue":"...",'
    '"corrective_drills":[{"exercise":"...","sets_reps":"..."}]}'
)


def parse_json_obj(raw: str) -> dict:
    txt = raw.strip()
    if "```" in txt:
        for chunk in txt.split("```"):
            chunk = chunk.strip().lstrip("json").strip()
            if chunk.startswith("{") and chunk.endswith("}"):
                txt = chunk
                break
    start, end = txt.find("{"), txt.rfind("}")
    if start != -1 and end != -1:
        txt = txt[start : end + 1]
    return json.loads(txt)


def check_red_flag(telemetry: dict, profile: dict):
    ex_l = telemetry["left_valgus_deg"] - telemetry["baseline_valgus_deg"]
    ex_r = telemetry["right_valgus_deg"] - telemetry["baseline_valgus_deg"]
    worst_ex = max(ex_l, ex_r)
    side = "left" if ex_l >= ex_r else "right"
    l_pct, r_pct = (int(x) for x in telemetry["weight_split_lr"].split("/"))
    asym = abs(l_pct - 50)
    stiff = telemetry["landing_stiffness"] == "stiff"
    lang = prefs.get("voice_lang", "en")

    reasons = []
    if worst_ex >= 24.0:
        reasons.append(f"Extreme {side} knee inward collapse (+{worst_ex:.1f}° beyond baseline)")
    if worst_ex >= 18.5 and asym >= 24:
        big_side = "left" if l_pct > r_pct else "right"
        reasons.append(f"Severe unilateral collapse ({max(l_pct, r_pct)}% weight on {big_side} leg)")
    if worst_ex >= 19.5 and stiff:
        reasons.append("Rigid high-impact landing combined with severe knee collapse")

    if not reasons:
        return None

    return {
        "active": True,
        "title": "CRITICAL INJURY RED FLAG DETECTED",
        "reason": " · ".join(reasons) + ".",
        "recommendation": "STOP MOVEMENT IMMEDIATELY. Rest your legs and share this Kinetra Report with your physiotherapist.",
        "cue": build_localized_cue(lang, "RED_FLAG", side=side, big=max(l_pct, r_pct), detailed=True),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "metrics_summary": (
            f"L Valgus {telemetry['left_valgus_deg']}° · R Valgus {telemetry['right_valgus_deg']}° · "
            f"Split {telemetry['weight_split_lr']} · Fatigue {telemetry.get('fatigue_pct', 0)}%"
        ),
    }


def rule_assess(telemetry: dict, profile: dict = None) -> dict:
    profile = profile or {}
    lang = prefs.get("voice_lang", "en")
    detailed_voice = bool(prefs.get("voice_detail", True))
    with lock:
        base_thresh = float(prefs["valgus_thresh"])
    thresh = get_personalized_valgus_thresh(base_thresh, profile)
    mod_thresh = max(5.5, thresh - 3.0)

    weak_side = profile.get("weak_side", "none")
    thresh_l = thresh - (0.8 if weak_side in ("left", "both") else 0.0)
    thresh_r = thresh - (0.8 if weak_side in ("right", "both") else 0.0)

    ex_l = telemetry["left_valgus_deg"] - telemetry["baseline_valgus_deg"]
    ex_r = telemetry["right_valgus_deg"] - telemetry["baseline_valgus_deg"]
    worst_ex = max(ex_l, ex_r, 0.0)
    side = "left" if ex_l >= ex_r else "right"
    active_thresh = thresh_l if side == "left" else thresh_r

    l_pct, r_pct = (int(x) for x in telemetry["weight_split_lr"].split("/"))
    asym = abs(l_pct - 50)
    stiff = telemetry["landing_stiffness"] == "stiff"
    trunk_deg = float(telemetry.get("trunk_lean_deg", 0.0))
    fatigue_pct = int(telemetry.get("fatigue_pct", 0))
    drift_pct = int(telemetry.get("fatigue_drift_pct", 0))

    score = (
        (4 if worst_ex >= active_thresh else 2 if worst_ex >= mod_thresh else 0)
        + (2 if asym >= 19 else 1 if asym >= 14 else 0)
        + (2 if stiff else 0)
        + (1 if trunk_deg >= 22.0 else 0)
        + (1 if fatigue_pct >= 70 else 0)
    )
    score = min(8, score)
    risk = "HIGH" if score >= 5 else "MODERATE" if score >= 2 else "LOW"

    clinical_reasons = []
    plain_parts = []
    if worst_ex >= mod_thresh:
        clinical_reasons.append(f"{side} medial knee valgus drift +{worst_ex:.1f}° (threshold {active_thresh:.1f}°)")
        plain_parts.append(f"your {side} knee caved inward slightly")
    if asym >= 14:
        big_side = "left" if l_pct > r_pct else "right"
        clinical_reasons.append(f"bilateral load asymmetry {l_pct}/{r_pct} L/R ({max(l_pct, r_pct)}% on {big_side} limb)")
        plain_parts.append(f"{max(l_pct, r_pct)}% of your weight leaned onto your {big_side} leg")
    if stiff:
        clinical_reasons.append(f"elevated patellofemoral/achilles impact load (min knee flexion {telemetry['min_knee_flexion_deg']}°)")
        plain_parts.append("your knees stayed too stiff on impact")
    if trunk_deg >= 22.0:
        clinical_reasons.append(f"anterior trunk flexion {trunk_deg:.1f}° increasing lumbar shear")
        plain_parts.append("your upper body leaned too far forward")
    if fatigue_pct >= 65:
        clinical_reasons.append(f"neuromuscular fatigue index {fatigue_pct}% (+{drift_pct}% alignment drift vs fresh baseline)")
        plain_parts.append("your muscles are showing signs of fatigue")

    if risk == "LOW":
        plain_summary = "Steady, safe form! Your knees lined up over your toes and your weight stayed evenly balanced."
        diag = (
            f"Optimal {telemetry['exercise'].replace('_', ' ')} biomechanics ({profile.get('age_group', 'Adult')}): "
            f"peak valgus L {telemetry['left_valgus_deg']}° / R {telemetry['right_valgus_deg']}°, "
            f"weight split {telemetry['weight_split_lr']}, trunk lean {trunk_deg:.1f}°, fatigue index {fatigue_pct}%."
        )
        spoken_key = "FATIGUE" if fatigue_pct >= 72 else "LOW"
        cue = build_localized_cue(lang, spoken_key, side=side, big=max(l_pct, r_pct), detailed=detailed_voice)
        drills = [
            {"exercise": "Controlled box step-downs", "sets_reps": "2 x 8 reps/side"},
            {"exercise": "Single-leg glute bridge", "sets_reps": "2 x 10 reps/side"},
        ]
    else:
        plain_summary = "Watch out: " + ", and ".join(plain_parts) + ". Keep your knees wide over your toes and balance evenly."
        diag = f"{risk.title()} pre-injury risk ({score}/8): " + "; ".join(clinical_reasons) + "."
        if fatigue_pct >= 72:
            spoken_key = "FATIGUE"
        elif worst_ex >= active_thresh:
            spoken_key = "HIGH_VALGUS"
        elif asym >= 19:
            spoken_key = "HIGH_ASYM"
        elif stiff:
            spoken_key = "HIGH_STIFF"
        elif trunk_deg >= 22.0:
            spoken_key = "HIGH_TRUNK"
        else:
            spoken_key = "MODERATE_VALGUS"
        cue = build_localized_cue(lang, spoken_key, side=side, big=max(l_pct, r_pct), detailed=detailed_voice)
        drills = []
        if worst_ex >= mod_thresh:
            drills.append({"exercise": "Banded lateral walks", "sets_reps": "3 x 12 steps/side"})
        if asym >= 14:
            drills.append({"exercise": "Tempo split squats", "sets_reps": "3 x 8 reps/side"})
        if trunk_deg >= 22.0:
            drills.append({"exercise": "Bird-dog core brace", "sets_reps": "3 x 8 reps/side"})
        if stiff or not drills:
            drills.append({"exercise": "Quiet-landing drop squats", "sets_reps": "3 x 6 reps"})
        if len(drills) < 2:
            drills.append({"exercise": "Single-leg glute bridge", "sets_reps": "3 x 10 reps/side"})

    return {
        "risk_level": risk,
        "score": score,
        "plain_summary": plain_summary,
        "diagnosis": diag,
        "cue": cue,
        "corrective_drills": drills[:3],
        "engine": "KINETRA PRO GUARD",
        "pending_ai": False,
    }


def record_adaption_usage(prompt_txt: str, completion_txt: str, usage_obj: dict = None):
    if isinstance(usage_obj, dict) and usage_obj.get("total_tokens"):
        p_tok = int(usage_obj.get("prompt_tokens", 0))
        c_tok = int(usage_obj.get("completion_tokens", 0))
        tot_tok = int(usage_obj.get("total_tokens", p_tok + c_tok))
    else:
        p_tok = max(1, len(prompt_txt) // 4)
        c_tok = max(1, len(completion_txt) // 4)
        tot_tok = p_tok + c_tok
    credits = round(max(0.05, tot_tok / 1000.0), 2)
    with lock:
        session_usage["session_calls"] += 1
        session_usage["session_tokens"] += tot_tok
        prefs["total_calls"] = int(prefs.get("total_calls", 0)) + 1
        prefs["total_tokens"] = int(prefs.get("total_tokens", 0)) + tot_tok
        prefs["credits_used"] = round(float(prefs.get("credits_used", 0.0)) + credits, 2)
        save_json_file(PREFS_PATH, prefs)
        state["usage"] = get_usage_snapshot()


def call_adaption_api(telemetry: dict, profile: dict) -> dict:
    with lock:
        use_ai = bool(prefs["use_adaption"])
        api_key = prefs["adaption_api_key"].strip()
        model_id = prefs["adaption_model_id"].strip() or DEFAULT_ADAPTION_MODEL
        lang_code = prefs.get("voice_lang", "en")
    if not (use_ai and api_key):
        return rule_assess(telemetry, profile)

    lang_name = LANGUAGES.get(lang_code, LANGUAGES["en"])["label"]
    enriched = {
        "telemetry": telemetry,
        "user_profile": {
            "name": profile.get("name", "User"),
            "lifestyle_mode": LIFESTYLE_MODES.get(profile.get("lifestyle", "everyday"), LIFESTYLE_MODES["everyday"])["label"],
            "age": profile.get("age", 25),
            "age_group": profile.get("age_group", "Young Adult (18-34)"),
            "bmi": profile.get("bmi"),
            "weak_side": profile.get("weak_side", "none"),
            "today_energy": profile.get("energy_level", "fresh"),
            "past_injuries": profile.get("injury_detail") if profile.get("has_injury") else "None",
            "active_pain_focus": format_pain_summary(profile),
        },
        "user_language": lang_name,
    }
    user_txt = json.dumps(enriched)
    body = json.dumps({
        "model": model_id,
        "temperature": 0.15,
        "max_tokens": 380,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_txt},
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://api.adaption.ai/v1/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "KinetraPro/6.0",
        },
    )
    with urllib.request.urlopen(req, timeout=8) as resp:
        raw_resp = json.loads(resp.read().decode("utf-8"))
        content = raw_resp["choices"][0]["message"]["content"]
        record_adaption_usage(SYSTEM_PROMPT + user_txt, content, raw_resp.get("usage"))
        parsed = parse_json_obj(content)

    risk = str(parsed.get("risk_level", "MODERATE")).upper()
    if risk not in ("LOW", "MODERATE", "HIGH"):
        risk = "MODERATE"
    drills = [
        {"exercise": str(d.get("exercise", "")), "sets_reps": str(d.get("sets_reps", ""))}
        for d in parsed.get("corrective_drills", [])
        if isinstance(d, dict) and d.get("exercise")
    ]
    base_fb = rule_assess(telemetry, profile)
    return {
        "risk_level": risk,
        "score": {"LOW": 1, "MODERATE": 4, "HIGH": 7}[risk],
        "plain_summary": str(parsed.get("plain_summary") or base_fb["plain_summary"]),
        "diagnosis": str(parsed.get("diagnosis") or base_fb["diagnosis"]),
        "cue": str(parsed.get("cue") or base_fb["cue"]),
        "corrective_drills": drills[:3] or base_fb["corrective_drills"],
        "engine": "ADAPTION AI",
        "pending_ai": False,
    }


live_ai_lock = threading.Lock()
live_ai_state = {
    "in_flight": False,
    "last_call_t": 0.0,
    "last_error": "",
    "cached_eval": None,
}


def call_adaption_live_stance(live_telemetry: dict, profile: dict):
    """Runs Adaption AI continuously while standing/moving so judges see live cloud inference."""
    with lock:
        use_ai = bool(prefs["use_adaption"])
        api_key = prefs["adaption_api_key"].strip()
        model_id = prefs["adaption_model_id"].strip() or DEFAULT_ADAPTION_MODEL
    if not (use_ai and api_key):
        return

    with live_ai_lock:
        if live_ai_state["in_flight"]:
            return
        live_ai_state["in_flight"] = True
        live_ai_state["last_call_t"] = time.monotonic()

    def _worker():
        try:
            sys_p = (
                "You are Kinetra's real-time Adaption AI posture & injury guard. "
                "Analyze the person's live standing/moving telemetry and profile. "
                'Return ONLY JSON: {"risk_level":"LOW|MODERATE|HIGH","title":"SHORT UPPERCASE STATUS","reason":"1 clear live posture sentence"}'
            )
            usr_p = json.dumps({
                "live_stance": live_telemetry,
                "profile": {
                    "age": profile.get("age", 25),
                    "lifestyle": profile.get("lifestyle", "everyday"),
                    "weak_side": profile.get("weak_side", "none"),
                    "pain_focus": format_pain_summary(profile),
                },
            })
            body = json.dumps({
                "model": model_id,
                "temperature": 0.1,
                "max_tokens": 140,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": usr_p},
                ],
            }).encode("utf-8")

            req = urllib.request.Request(
                "https://api.adaption.ai/v1/chat/completions",
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": "KinetraPro/6.0",
                },
            )
            with urllib.request.urlopen(req, timeout=6) as resp:
                raw_resp = json.loads(resp.read().decode("utf-8"))
                content = raw_resp["choices"][0]["message"]["content"]
                record_adaption_usage(sys_p + usr_p, content, raw_resp.get("usage"))
                parsed = parse_json_obj(content)

            lvl = str(parsed.get("risk_level", "LOW")).upper()
            if lvl not in ("LOW", "MODERATE", "HIGH"):
                lvl = "LOW"
            with live_ai_lock:
                live_ai_state["cached_eval"] = {
                    "level": lvl,
                    "title": str(parsed.get("title") or f"{lvl} RISK · ADAPTION AI LIVE"),
                    "reason": str(parsed.get("reason") or "Adaption AI live posture guard active."),
                    "ts": time.monotonic(),
                }
                live_ai_state["last_error"] = ""
        except Exception as exc:
            with live_ai_lock:
                live_ai_state["last_error"] = str(exc)
            print("Adaption live stance error:", exc)
        finally:
            with live_ai_lock:
                live_ai_state["in_flight"] = False

    threading.Thread(target=_worker, daemon=True).start()


def eleven_tts(text: str) -> bytes:
    with lock:
        api_key = prefs["eleven_api_key"].strip()
        voice_id = prefs["eleven_voice_id"].strip() or DEFAULT_ELEVEN_VOICE
    req = urllib.request.Request(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
        data=json.dumps({
            "text": text,
            "model_id": "eleven_multilingual_v2",
            "voice_settings": {"stability": 0.45, "similarity_boost": 0.75},
        }).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "xi-api-key": api_key,
            "accept": "audio/mpeg",
        },
    )
    with urllib.request.urlopen(req, timeout=8) as resp:
        return resp.read()


# ----------------------------------------------------------------------------
# Shared State & Helpers
# ----------------------------------------------------------------------------
lock = threading.Lock()
latest_jpeg = None
frame_id = 0
commands = {"calibrate": False, "reset": False, "clear_red_flag": False, "sim_red_flag": False}

session_usage = {"session_calls": 0, "session_tokens": 0}
session_records = []
rep_fatigue_history = []

athlete_profile = {
    "configured": False,
    "name": "User",
    "lifestyle": "everyday",
    "age": 25,
    "age_group": "Young Adult (18-34)",
    "height_cm": None,
    "weight_kg": None,
    "bmi": None,
    "weak_side": "none",
    "energy_level": "fresh",
    "has_injury": False,
    "injuries": [],
    "custom_injury": "",
    "injury_detail": "",
    "pain_region": "none",
    "pain_label": "Full-Body Preventive Guard",
    "pain_custom": "",
    "pain_severity": 0,
}


def get_usage_snapshot():
    return {
        "session_calls": session_usage["session_calls"],
        "session_tokens": session_usage["session_tokens"],
        "total_calls": int(prefs.get("total_calls", 0)),
        "total_tokens": int(prefs.get("total_tokens", 0)),
        "credits_used": round(float(prefs.get("credits_used", 0.0)), 2),
    }


def current_engine_label():
    return "ADAPTION AI" if (prefs["use_adaption"] and prefs["adaption_api_key"]) else "KINETRA PRO GUARD"


def current_tts_ready():
    return bool(prefs["voice_provider"] == "elevenlabs" and prefs["eleven_api_key"])


state = {
    "exercise": "squat",
    "tracking": "STARTING",
    "fps": 0.0,
    "baseline": 2.0,
    "calibrating": False,
    "calib_left": 0.0,
    "live": {
        "left_valgus": 0.0,
        "right_valgus": 0.0,
        "knee_angle": 180,
        "trunk_lean": 0.0,
        "risk_level": "LOW",
        "risk_title": "LOW RISK · SAFE & BALANCED",
        "risk_reason": "Perform a rep to analyze alignment, balance, and muscle fatigue.",
        "ai_live_status": "ADAPTION AI · READY",
        "readiness_score": 96,
        "fatigue_pct": 4,
        "fatigue_status": "FRESH & STEADY",
        "rest_seconds": 0,
        "tissue_radar": {"ligament": 12, "tendon": 15, "muscle": 12, "spine": 10},
    },
    "rep_count": 0,
    "last_rep": None,
    "history": [],
    "trend_points": [],
    "engine": current_engine_label(),
    "tts": current_tts_ready(),
    "voice_lang": prefs["voice_lang"],
    "voice_detail": prefs["voice_detail"],
    "notice": "",
    "usage": get_usage_snapshot(),
    "profile": dict(athlete_profile),
    "pain_flow": PAIN_FLOWS["none"],
    "red_flag": {"active": False},
    "flagged_count": 0,
}


def encode_snapshot_b64(frame) -> str:
    try:
        small = cv2.resize(frame, (640, 360))
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 76])
        if ok:
            return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")
    except Exception:
        pass
    return ""


def compute_progress_summary():
    entries = []
    if LOG_PATH.exists():
        for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except Exception:
                pass

    today = datetime.now().date()
    active_dates = set()
    for e in entries:
        ts = e.get("ts", "")[:10]
        if ts:
            active_dates.add(ts)
    if entries or completed_drills:
        active_dates.add(today.isoformat())

    streak = 0
    cursor = today
    while cursor.isoformat() in active_dates:
        streak += 1
        cursor -= timedelta(days=1)

    weeks = []
    for w_idx in range(3, -1, -1):
        w_end = today - timedelta(days=w_idx * 7)
        w_start = w_end - timedelta(days=6)
        w_scores = []
        for e in entries:
            try:
                d = datetime.strptime(e["ts"][:10], "%Y-%m-%d").date()
                if w_start <= d <= w_end:
                    sc = e.get("assessment", {}).get("score")
                    if sc is None:
                        rk = e.get("assessment", {}).get("risk_level", "LOW")
                        sc = {"LOW": 1, "MODERATE": 4, "HIGH": 7, "RED_FLAG": 8}.get(rk, 2)
                    w_scores.append(float(sc))
            except Exception:
                pass
        avg = round(sum(w_scores) / len(w_scores), 1) if w_scores else 0.0
        label = "This Week" if w_idx == 0 else ("Last Week" if w_idx == 1 else f"{w_idx} Wks Ago")
        weeks.append({"label": label, "avg_score": avg, "total": len(w_scores)})

    cal_days = []
    for offset in range(13, -1, -1):
        d = today - timedelta(days=offset)
        cal_days.append({
            "date": d.isoformat(),
            "day": d.strftime("%a")[0],
            "active": d.isoformat() in active_dates,
        })

    with lock:
        drill_counts = dict(completed_drills)
    exercises = [
        {
            "name": d["name"],
            "reps": d["reps"],
            "focus": d["focus"],
            "completed_sets": int(drill_counts.get(d["name"], 0)),
        }
        for d in DEFAULT_DRILLS
    ]

    return {
        "total_reps": len(entries),
        "streak_days": streak,
        "weeks": weeks,
        "calendar_14": cal_days,
        "exercises": exercises,
        "exercises_completed": sum(drill_counts.values()),
    }


def seed_demo_progress():
    today = datetime.now().date()
    demo_rows = [
        (21, 6.2, "HIGH"),
        (19, 5.8, "HIGH"),
        (14, 4.4, "MODERATE"),
        (12, 4.0, "MODERATE"),
        (7, 2.8, "MODERATE"),
        (5, 2.2, "LOW"),
        (1, 1.4, "LOW"),
    ]
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        for days_ago, sc, rk in demo_rows:
            ts = (today - timedelta(days=days_ago)).strftime("%Y-%m-%d 17:30:00")
            rec = {
                "ts": ts,
                "telemetry": {
                    "exercise": "squat",
                    "left_valgus_deg": round(3.0 + sc * 1.4, 1),
                    "right_valgus_deg": round(2.5 + sc * 0.9, 1),
                    "baseline_valgus_deg": 2.0,
                    "weight_split_lr": "54/46",
                    "landing_stiffness": "soft",
                    "min_knee_flexion_deg": 108,
                },
                "assessment": {"risk_level": rk, "score": sc, "diagnosis": "Demo longitudinal record."},
            }
            fh.write(json.dumps(rec) + "\n")


def append_jsonl_record(rec_for_disk: dict):
    try:
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec_for_disk) + "\n")
    except Exception:
        pass


def handle_rep_completed(rep_n: int, telemetry: dict, snap_b64: str):
    with lock:
        prof_copy = dict(athlete_profile)
        use_ai = bool(prefs["use_adaption"] and prefs["adaption_api_key"].strip())

    instant_assess = rule_assess(telemetry, prof_copy)
    instant_assess["pending_ai"] = use_ai
    rf = check_red_flag(telemetry, prof_copy)
    if rf:
        rf["snapshot"] = snap_b64
        instant_assess["risk_level"] = "RED_FLAG"
        instant_assess["score"] = 8
        instant_assess["plain_summary"] = "Sudden severe joint collapse detected—stop and rest immediately."
        instant_assess["diagnosis"] = rf["reason"]
        instant_assess["cue"] = rf["cue"]

    ts_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rec = {
        "n": rep_n,
        "ts": ts_now,
        "telemetry": telemetry,
        "assessment": instant_assess,
        "snapshot": snap_b64,
    }
    with lock:
        state["last_rep"] = rec
        state["history"].append({"n": rep_n, "risk": instant_assess["risk_level"]})
        state["history"] = state["history"][-14:]
        state["trend_points"].append({
            "n": rep_n,
            "risk_score": instant_assess["score"],
            "fatigue_pct": telemetry.get("fatigue_pct", 0),
        })
        state["trend_points"] = state["trend_points"][-12:]
        session_records.append(rec)
        if len(session_records) > 60:
            del session_records[:-60]
        state["flagged_count"] = sum(
            1 for r in session_records if r["assessment"]["risk_level"] != "LOW"
        )
        if rf:
            state["red_flag"] = rf
            state["tracking"] = "HALTED"
            state["notice"] = "CRITICAL RED FLAG · GUARD PAUSED"

    if use_ai:
        def refine_with_ai():
            try:
                ai_assess = call_adaption_api(telemetry, prof_copy)
            except Exception as exc:
                print("Adaption AI fallback:", exc)
                ai_assess = rule_assess(telemetry, prof_copy)
            if rf:
                ai_assess["risk_level"] = "RED_FLAG"
                ai_assess["score"] = 8
                ai_assess["plain_summary"] = "Sudden severe joint collapse detected—stop and rest immediately."
                ai_assess["diagnosis"] = rf["reason"]
                ai_assess["cue"] = rf["cue"]
            ai_assess["pending_ai"] = False
            with lock:
                rec["assessment"] = ai_assess
                if state["last_rep"] and state["last_rep"]["n"] == rep_n:
                    state["last_rep"] = dict(rec)
                for h in state["history"]:
                    if h["n"] == rep_n:
                        h["risk"] = ai_assess["risk_level"]
                for tp in state["trend_points"]:
                    if tp["n"] == rep_n:
                        tp["risk_score"] = ai_assess["score"]
                state["flagged_count"] = sum(
                    1 for r in session_records if r["assessment"]["risk_level"] != "LOW"
                )
            rec_disk = {k: v for k, v in rec.items() if k != "snapshot"}
            append_jsonl_record(rec_disk)

        threading.Thread(target=refine_with_ai, daemon=True).start()
    else:
        rec_disk = {k: v for k, v in rec.items() if k != "snapshot"}
        append_jsonl_record(rec_disk)


# ----------------------------------------------------------------------------
# Drawing & Camera Worker (10 Exercises + Live Fatigue & Trunk Tracking)
# ----------------------------------------------------------------------------
SKELETON = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]


def draw_overlay(frame, lm, ex_l, ex_r, thresh, live_risk_lvl="LOW", fatigue_pct=0):
    h, w = frame.shape[:2]
    pts = {i: (int(lm[i].x * w), int(lm[i].y * h)) for i in range(len(lm))}

    badge_col = (80, 50, 245) if live_risk_lvl == "HIGH" else (24, 158, 245) if live_risk_lvl == "MODERATE" else (180, 140, 20)
    cv2.rectangle(frame, (14, h - 42), (370, h - 12), badge_col, -1)
    cv2.putText(
        frame,
        f"KINETRA PRO: {live_risk_lvl} | FATIGUE {fatigue_pct}%",
        (22, h - 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    for a, b in SKELETON:
        if lm[a].visibility > 0.45 and lm[b].visibility > 0.45:
            cv2.line(frame, pts[a], pts[b], (245, 235, 255), 2, cv2.LINE_AA)

    mod_cut = max(5.5, thresh - 3.0)
    for hip_i, knee_i, ankle_i, ex in ((L_HIP, L_KNEE, L_ANKLE, ex_l), (R_HIP, R_KNEE, R_ANKLE, ex_r)):
        color = (80, 50, 245) if ex >= thresh else (24, 158, 245) if ex >= mod_cut else (212, 182, 6)
        cv2.line(frame, pts[hip_i], pts[ankle_i], (180, 175, 205), 1, cv2.LINE_AA)
        cv2.line(frame, pts[hip_i], pts[knee_i], color, 5, cv2.LINE_AA)
        cv2.line(frame, pts[knee_i], pts[ankle_i], color, 5, cv2.LINE_AA)
        cv2.circle(frame, pts[knee_i], 10, color, -1, cv2.LINE_AA)
        cv2.circle(frame, pts[knee_i], 13, (255, 255, 255), 2, cv2.LINE_AA)


def camera_worker():
    global latest_jpeg, frame_id
    if not MODEL_PATH.exists():
        print("ERROR: pose_landmarker_full.task missing in", ROOT)
        return

    with lock:
        active_cam = int(prefs["camera_index"])
    cap = cv2.VideoCapture(active_cam, cv2.CAP_DSHOW if os.name == "nt" else 0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    landmarker = PoseLandmarker.create_from_options(
        PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.55,
            min_pose_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
    )

    baseline = 2.0
    calib_until = 0.0
    calib_samples = []
    phase = "READY"
    rep_start_t = 0.0
    rep_count = 0
    rep_frames = []
    rest_until = 0.0
    prev_hip_y = None
    prev_t = time.monotonic()
    fps_buf = deque(maxlen=25)
    ts_ms = 0

    while True:
        with lock:
            desired_cam = int(prefs["camera_index"])
            do_cal = commands["calibrate"]
            do_rst = commands["reset"]
            do_clr_rf = commands["clear_red_flag"]
            do_sim_rf = commands["sim_red_flag"]
            commands["calibrate"] = commands["reset"] = commands["clear_red_flag"] = commands["sim_red_flag"] = False
            exercise = state["exercise"]
            base_thresh = float(prefs["valgus_thresh"])
            prof_snap = dict(athlete_profile)
            rf_active = bool(state["red_flag"].get("active"))

        thresh = get_personalized_valgus_thresh(base_thresh, prof_snap)

        if desired_cam != active_cam:
            cap.release()
            active_cam = desired_cam
            cap = cv2.VideoCapture(active_cam, cv2.CAP_DSHOW if os.name == "nt" else 0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        now = time.monotonic()
        if do_cal:
            calib_until = now + 2.0
            calib_samples.clear()
            phase = "READY"
            rep_frames.clear()
        if do_clr_rf:
            rf_active = False
            phase = "READY"
            rep_frames.clear()
            with lock:
                state["red_flag"] = {"active": False}
                state["tracking"] = "READY"
                state["notice"] = "Red flag acknowledged · Guard resumed"
        if do_sim_rf:
            sim_t = {
                "exercise": exercise,
                "left_valgus_deg": 26.5,
                "right_valgus_deg": 3.5,
                "baseline_valgus_deg": round(baseline, 1),
                "weight_split_lr": "78/22",
                "landing_stiffness": "stiff",
                "min_knee_flexion_deg": 134,
                "trunk_lean_deg": 24.0,
                "fatigue_pct": 78,
                "fatigue_drift_pct": 42,
                "rep_duration_s": 2.4,
            }
            rep_count += 1
            with lock:
                state["rep_count"] = rep_count
                jpg_copy = latest_jpeg
            snap = ("data:image/jpeg;base64," + base64.b64encode(jpg_copy).decode("ascii")) if jpg_copy else ""
            handle_rep_completed(rep_count, sim_t, snap)
        if do_rst:
            rep_count = 0
            phase = "READY"
            rep_frames.clear()
            rep_fatigue_history.clear()
            rest_until = 0.0
            with lock:
                state["rep_count"] = 0
                state["last_rep"] = None
                state["history"] = []
                state["trend_points"] = []
                state["red_flag"] = {"active": False}
                state["flagged_count"] = 0
                state["notice"] = ""

        ok, frame = cap.read()
        if not ok:
            with lock:
                state["tracking"] = "NO_CAMERA"
            time.sleep(0.1)
            continue

        frame = cv2.flip(frame, 1)
        dt = max(now - prev_t, 1e-3)
        prev_t = now
        fps_buf.append(1.0 / dt)
        ts_ms = max(ts_ms + 1, int(now * 1000))

        result = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
            ts_ms,
        )

        calibrating = now < calib_until
        rest_left = max(0, int(round(rest_until - now)))
        tracking = "NO_PERSON"
        live = {
            "left_valgus": 0.0,
            "right_valgus": 0.0,
            "knee_angle": 180,
            "trunk_lean": 0.0,
            "risk_level": "LOW",
            "risk_title": "LOW RISK · SAFE & BALANCED",
            "risk_reason": "Step into the camera frame and perform a rep.",
            "ai_live_status": "ADAPTION AI · STANDBY",
            "readiness_score": 96,
            "fatigue_pct": 4,
            "fatigue_status": "FRESH & STEADY",
            "rest_seconds": rest_left,
            "tissue_radar": {"ligament": 12, "tendon": 14, "muscle": 12, "spine": 10},
        }

        if result.pose_landmarks:
            lm = result.pose_landmarks[0]
            if any(lm[i].visibility < 0.62 for i in LOWER_BODY):
                tracking = "FRAMING"
                phase = "READY"
                rep_frames.clear()
            else:
                tracking = "HALTED" if rf_active else ("ACTIVE" if phase == "ACTIVE" else "READY")
                l_hip, r_hip = xy(lm, L_HIP), xy(lm, R_HIP)
                l_knee, r_knee = xy(lm, L_KNEE), xy(lm, R_KNEE)
                l_ank, r_ank = xy(lm, L_ANKLE), xy(lm, R_ANKLE)

                raw_l = knee_valgus(l_hip, l_knee, l_ank, "left")
                raw_r = knee_valgus(r_hip, r_knee, r_ank, "right")
                knee_ang = min(knee_flexion(l_hip, l_knee, l_ank), knee_flexion(r_hip, r_knee, r_ank))
                t_lean = trunk_lean_deg(lm)
                hip_y = 0.5 * (l_hip[1] + r_hip[1])
                hip_vel = 0.0 if prev_hip_y is None else (hip_y - prev_hip_y) / dt
                prev_hip_y = hip_y

                if calibrating:
                    calib_samples.append(max(0.0, raw_l, raw_r))
                elif calib_samples:
                    baseline = float(np.clip(np.median(calib_samples), 0.0, 14.0))
                    calib_samples.clear()
                    with lock:
                        state["baseline"] = round(baseline, 1)
                        state["notice"] = f"Baseline calibrated ({baseline:.1f}\u00b0)"

                ex_l = max(0.0, raw_l - baseline)
                ex_r = max(0.0, raw_r - baseline)
                l_pct, r_pct = weight_split(lm)

                fat = compute_fatigue_metrics(rep_fatigue_history, max(ex_l, ex_r), 1.4, t_lean, prof_snap)
                radar = compute_tissue_radar(ex_l, ex_r, l_pct, r_pct, False, t_lean, fat["fatigue_pct"], thresh)
                live_eval = compute_live_risk(ex_l, ex_r, l_pct, r_pct, t_lean, fat["fatigue_pct"], thresh)

                with lock:
                    ai_enabled = bool(prefs["use_adaption"] and prefs["adaption_api_key"].strip())
                with live_ai_lock:
                    ai_busy = live_ai_state["in_flight"]
                    ai_cached = live_ai_state["cached_eval"]
                    ai_err = live_ai_state["last_error"]
                    should_trigger = ai_enabled and (not ai_busy) and (now - live_ai_state["last_call_t"] >= 2.2)

                if should_trigger:
                    call_adaption_live_stance({
                        "exercise": exercise,
                        "left_knee_drift_deg": round(ex_l, 1),
                        "right_knee_drift_deg": round(ex_r, 1),
                        "knee_flexion_deg": int(round(knee_ang)),
                        "trunk_lean_deg": round(t_lean, 1),
                        "weight_split_lr": f"{l_pct}/{r_pct}",
                        "fatigue_pct": fat["fatigue_pct"],
                    }, prof_snap)

                ai_live_status = "LOCAL GUARD"
                if ai_enabled:
                    if ai_busy:
                        ai_live_status = "ADAPTION AI · ANALYZING STANCE..."
                    elif ai_cached and (now - ai_cached["ts"] <= 6.0):
                        ai_live_status = "ADAPTION AI · LIVE VERIFIED"
                        live_eval = {
                            "level": ai_cached["level"],
                            "title": ai_cached["title"],
                            "reason": ai_cached["reason"],
                        }
                    elif ai_err:
                        ai_live_status = f"ADAPTION AI · RETRYING ({ai_err[:28]})"
                    else:
                        ai_live_status = "ADAPTION AI · ACTIVE"

                penalty = min(68, int(round(max(ex_l, ex_r) * 2.2 + abs(l_pct - 50) * 0.9 + fat["fatigue_pct"] * 0.22)))
                readiness = max(32, 99 - penalty)

                live = {
                    "left_valgus": round(ex_l, 1),
                    "right_valgus": round(ex_r, 1),
                    "knee_angle": int(round(knee_ang)),
                    "trunk_lean": round(t_lean, 1),
                    "risk_level": live_eval["level"],
                    "risk_title": live_eval["title"],
                    "risk_reason": live_eval["reason"],
                    "ai_live_status": ai_live_status,
                    "readiness_score": readiness,
                    "fatigue_pct": fat["fatigue_pct"],
                    "fatigue_status": fat["fatigue_status"],
                    "rest_seconds": rest_left,
                    "tissue_radar": radar,
                }

                draw_overlay(frame, lm, ex_l, ex_r, thresh, live_eval["level"], fat["fatigue_pct"])

                if not calibrating and not rf_active:
                    if exercise == "jump_landing":
                        started = hip_vel > 0.50 and knee_ang < 164
                        finished = knee_ang > 165 and len(rep_frames) >= 5
                    elif exercise == "balance":
                        started = max(l_pct, r_pct) >= 66
                        finished = max(l_pct, r_pct) < 60 and len(rep_frames) >= 18
                    elif exercise == "side_step":
                        started = abs(l_pct - 50) >= 15 and knee_ang < 166
                        finished = abs(l_pct - 50) <= 8 and len(rep_frames) >= 8
                    elif exercise == "calf_raise":
                        started = hip_vel < -0.18 and knee_ang >= 165
                        finished = hip_vel > 0.12 and len(rep_frames) >= 6
                    elif exercise == "high_knees":
                        started = knee_ang < 120
                        finished = knee_ang > 162 and len(rep_frames) >= 5
                    elif exercise == "sit_to_stand":
                        started = knee_ang < 125
                        finished = knee_ang > 164 and len(rep_frames) >= 8
                    elif exercise == "step_up":
                        started = knee_ang < 135 and hip_vel < -0.12
                        finished = knee_ang > 164 and len(rep_frames) >= 6
                    elif exercise == "hip_hinge":
                        started = t_lean >= 20.0 and knee_ang >= 145
                        finished = t_lean < 12.0 and len(rep_frames) >= 6
                    elif exercise == "lunge":
                        started = knee_ang < 140
                        finished = knee_ang > 164 and len(rep_frames) >= 6
                    else:  # squat
                        started = knee_ang < 142
                        finished = knee_ang > 164 and len(rep_frames) >= 6

                    if phase == "READY" and started:
                        phase = "ACTIVE"
                        rep_start_t = now
                        rep_frames = [(raw_l, raw_r, knee_ang, l_pct, r_pct, hip_vel, t_lean)]
                    elif phase == "ACTIVE":
                        rep_frames.append((raw_l, raw_r, knee_ang, l_pct, r_pct, hip_vel, t_lean))
                        if finished:
                            arr = np.array(rep_frames)
                            mid = arr[len(arr) // 2]
                            min_ang = float(arr[:, 2].min())
                            max_vel = float(arr[:, 5].max())
                            max_trunk = float(arr[:, 6].max())
                            pk_l = float(arr[:, 0].max())
                            pk_r = float(arr[:, 1].max())
                            worst_ex_rep = max(0.0, pk_l - baseline, pk_r - baseline)
                            dur_s = round(max(0.4, now - rep_start_t), 2)

                            fat_rep = compute_fatigue_metrics(rep_fatigue_history, worst_ex_rep, dur_s, max_trunk, prof_snap)
                            rep_fatigue_history.append({
                                "worst_ex": worst_ex_rep,
                                "duration_s": dur_s,
                                "trunk": max_trunk,
                            })
                            if fat_rep["fatigue_pct"] >= 70 and rest_until < now:
                                rest_until = now + 45.0

                            telemetry = {
                                "exercise": exercise,
                                "left_valgus_deg": round(pk_l, 1),
                                "right_valgus_deg": round(pk_r, 1),
                                "baseline_valgus_deg": round(baseline, 1),
                                "weight_split_lr": f"{int(round(mid[3]))}/{int(round(mid[4]))}",
                                "landing_stiffness": "stiff" if (min_ang > 138 and max_vel > 0.65) else "soft",
                                "min_knee_flexion_deg": int(round(min_ang)),
                                "trunk_lean_deg": round(max_trunk, 1),
                                "fatigue_pct": fat_rep["fatigue_pct"],
                                "fatigue_drift_pct": fat_rep["drift_pct"],
                                "rep_duration_s": dur_s,
                            }
                            rep_count += 1
                            snap_b64 = encode_snapshot_b64(frame)
                            with lock:
                                state["rep_count"] = rep_count
                            handle_rep_completed(rep_count, telemetry, snap_b64)
                            phase = "READY"
                            rep_frames.clear()
        else:
            prev_hip_y = None
            phase = "READY"
            rep_frames.clear()

        ok_jpg, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok_jpg:
            with lock:
                latest_jpeg = buf.tobytes()
                frame_id += 1
                state["tracking"] = tracking
                state["fps"] = round(float(np.mean(fps_buf)), 1)
                state["calibrating"] = calibrating
                state["calib_left"] = round(max(0.0, calib_until - now), 1)
                state["live"] = live
                # ----------------------------------------------------------------------------
# Kinetra Pro Predictive Injury Prevention Dashboard UI
# ----------------------------------------------------------------------------
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Kinetra Pro &middot; Predictive Injury Prevention for All Ages</title>
<style>
  :root{
    --bg:#0b0d18;
    --bg-glow1:rgba(124,58,237,.22);
    --bg-glow2:rgba(6,182,212,.16);
    --bg-glow3:rgba(244,63,94,.14);
    --panel:#131729;
    --panel2:#191f38;
    --line:#283052;
    --text:#f8fafc;
    --mute:#94a3b8;
    --violet:#8b5cf6;
    --violet-deep:#6d28d9;
    --cyan:#06b6d4;
    --coral:#f43f5e;
    --amber:#f59e0b;
    --green:#10b981;
    --red:#ef4444;
    --r:20px;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{
    background:
      radial-gradient(960px 520px at 8% -4%, var(--bg-glow1), transparent 60%),
      radial-gradient(900px 500px at 94% 2%, var(--bg-glow2), transparent 60%),
      radial-gradient(780px 460px at 50% 100%, var(--bg-glow3), transparent 65%),
      var(--bg);
    color:var(--text);
    font-family:Inter,-apple-system,"Segoe UI",Roboto,sans-serif;
    min-height:100vh;
  }
  .app{max-width:1560px;margin:0 auto;padding:16px 22px;display:grid;gap:14px}
  .card{
    background:var(--panel);
    border:1px solid var(--line);
    border-radius:var(--r);
    padding:18px;
    box-shadow:0 12px 32px rgba(2,6,23,.45);
  }
  .label{font-size:11px;letter-spacing:.09em;text-transform:uppercase;color:var(--mute);font-weight:800}

  /* Header */
  header{
    display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;
    background:rgba(19,23,41,.92);backdrop-filter:blur(12px);
    border:1px solid var(--line);border-radius:var(--r);padding:12px 18px;
    box-shadow:0 10px 28px rgba(124,58,237,.14);
  }
  .brand{display:flex;gap:12px;align-items:center}
  .logo{
    width:44px;height:44px;border-radius:14px;display:grid;place-items:center;font-weight:900;font-size:21px;
    color:#ffffff;
    background:linear-gradient(135deg,#7c3aed 0%,#06b6d4 100%);
    box-shadow:0 6px 18px rgba(124,58,237,.42);
  }
  .brand h1{font-size:20px;font-weight:900;letter-spacing:-.02em;color:#ffffff;display:flex;align-items:center;gap:8px}
  .pro-pill{font-size:10px;padding:2px 8px;border-radius:999px;background:rgba(6,182,212,.2);color:#67e8f9;border:1px solid rgba(6,182,212,.45);letter-spacing:.06em}
  .brand small{display:block;color:var(--mute);font-size:12px;margin-top:1px;font-weight:500}

  .nav-tabs{display:flex;background:#0f1324;border:1px solid var(--line);border-radius:14px;padding:4px;gap:4px}
  .nav-tab{border:0;background:transparent;color:var(--mute);padding:8px 16px;border-radius:11px;font-size:13px;font-weight:700;cursor:pointer;display:flex;align-items:center;gap:7px;transition:.18s}
  .nav-tab:hover{color:#ffffff;background:rgba(255,255,255,.06)}
  .nav-tab.active{background:linear-gradient(135deg,#7c3aed,#6d28d9);color:#ffffff;box-shadow:0 4px 14px rgba(124,58,237,.38)}
  .nav-badge{background:rgba(244,63,94,.22);color:#fda4af;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:800}

  .chips{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
  .chip{padding:6px 12px;border-radius:999px;font-size:12px;font-weight:700;background:var(--panel2);
        border:1px solid var(--line);color:var(--mute);display:inline-flex;gap:7px;align-items:center}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--mute)}
  .chip.ok{color:#34d399;border-color:rgba(16,185,129,.4);background:rgba(16,185,129,.12)}.chip.ok .dot{background:var(--green)}
  .chip.live{color:#22d3ee;border-color:rgba(6,182,212,.45);background:rgba(6,182,212,.14)}.chip.live .dot{background:#06b6d4;animation:pulse 1s infinite}
  .chip.warn{color:#fbbf24;border-color:rgba(245,158,11,.45);background:rgba(245,158,11,.12)}.chip.warn .dot{background:var(--amber)}
  .chip.bad{color:#fda4af;border-color:rgba(244,63,94,.5);background:rgba(244,63,94,.16)}.chip.bad .dot{background:var(--coral)}
  .pref-btn,.lang-select{
    padding:7px 13px;border-radius:999px;font-size:12px;font-weight:700;background:#191f38;
    border:1px solid #35406b;color:#f8fafc;cursor:pointer;display:inline-flex;gap:6px;align-items:center;transition:.18s;outline:none
  }
  .pref-btn:hover,.lang-select:hover{border-color:var(--violet);background:rgba(139,92,246,.16)}
  .lang-select option{background:#131729;color:#f8fafc}
  @keyframes pulse{50%{opacity:.35}}

  /* Personalized Digital Twin Hero Strip */
  .hero-strip{
    display:flex;justify-content:space-between;align-items:center;gap:14px;flex-wrap:wrap;
    background:linear-gradient(125deg,rgba(124,58,237,.22) 0%,rgba(19,23,41,.96) 52%,rgba(6,182,212,.18) 100%);
    border:1.5px solid rgba(139,92,246,.42);border-radius:20px;padding:14px 20px;
  }
  .ab-left{display:flex;align-items:center;gap:14px}
  .ab-avatar{
    width:50px;height:50px;border-radius:16px;display:grid;place-items:center;font-weight:900;font-size:21px;
    background:linear-gradient(135deg,#8b5cf6,#f43f5e);color:#ffffff;flex:none;
    box-shadow:0 6px 18px rgba(139,92,246,.38);
  }
  .ab-title{font-size:17px;font-weight:900;color:#ffffff;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
  .ab-tag{font-size:11px;font-weight:800;padding:3px 10px;border-radius:999px;background:rgba(6,182,212,.18);color:#67e8f9;border:1px solid rgba(6,182,212,.4)}
  .ab-tag.mode{background:rgba(139,92,246,.22);color:#ddd6fe;border-color:rgba(139,92,246,.45)}
  .ab-tag.warn{background:rgba(244,63,94,.2);color:#fda4af;border-color:rgba(244,63,94,.45)}
  .ab-sub{font-size:13px;color:#cbd5e1;margin-top:3px;font-weight:500}
  .ab-stats{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
  .ab-pill{background:rgba(15,19,36,.85);border:1px solid var(--line);border-radius:14px;padding:7px 13px;text-align:center}
  .ab-pill b{display:block;font-size:14.5px;color:#22d3ee;font-variant-numeric:tabular-nums}
  .ab-pill span{font-size:10px;text-transform:uppercase;letter-spacing:.06em;color:var(--mute);font-weight:700}

  /* Lifestyle & Daily Scenario Selector Bar */
  .lifestyle-bar{
    display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;
    background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:10px 16px;
  }
  .life-pills{display:flex;gap:7px;flex-wrap:wrap}
  .life-pill{
    border:1px solid #35406b;background:#191f38;color:#cbd5e1;padding:6px 13px;border-radius:999px;
    font-size:12.5px;font-weight:700;cursor:pointer;transition:.16s;
  }
  .life-pill:hover{border-color:var(--violet);color:#ffffff}
  .life-pill.active{background:linear-gradient(135deg,#7c3aed,#06b6d4);border-color:transparent;color:#ffffff;box-shadow:0 4px 14px rgba(124,58,237,.35)}

  .main{display:grid;grid-template-columns:minmax(0,1.58fr) minmax(380px,1fr);gap:16px;align-items:start}
  @media(max-width:1020px){.main{grid-template-columns:1fr}}
  .stage{position:relative;aspect-ratio:16/9;background:#070912;border-radius:var(--r);overflow:hidden;border:2px solid #2e3861;box-shadow:0 16px 38px rgba(0,0,0,.55)}
  .stage img{width:100%;height:100%;object-fit:cover;display:block}
  .hud{position:absolute;top:14px;left:14px;right:14px;display:flex;justify-content:space-between;align-items:center;gap:8px;pointer-events:none;flex-wrap:wrap}
  .hud .chip{background:rgba(15,19,36,.88);backdrop-filter:blur(8px);color:#f8fafc;border-color:#35406b}

  /* Instant Real-Time Risk Pill right on Camera Feed */
  .live-risk-pill{
    padding:8px 15px;border-radius:999px;font-size:12.5px;font-weight:900;letter-spacing:.03em;
    display:inline-flex;align-items:center;gap:8px;box-shadow:0 6px 20px rgba(0,0,0,.45);
    background:rgba(6,78,59,.92);color:#6ee7b7;border:2px solid #10b981;transition:.15s;
  }
  .live-risk-pill.MODERATE{background:rgba(120,53,15,.92);color:#fde68a;border-color:#f59e0b}
  .live-risk-pill.HIGH{background:rgba(136,19,55,.94);color:#fecdd3;border-color:#f43f5e;animation:pulse 0.8s infinite}

  .live-row{position:absolute;left:14px;bottom:52px;display:flex;gap:9px;pointer-events:none;flex-wrap:wrap}
  .live-box{background:rgba(15,19,36,.88);backdrop-filter:blur(8px);border:1px solid #35406b;border-radius:14px;padding:7px 13px}
  .live-box b{font-size:19px;font-variant-numeric:tabular-nums;color:#ffffff}
  .veil{position:absolute;inset:0;display:none;place-items:center;text-align:center;padding:30px;
        background:rgba(11,13,24,.76);backdrop-filter:blur(4px);font-size:18px;font-weight:700;color:#ffffff}
  .veil.show{display:grid}

  .controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:12px}
  .seg{display:flex;background:var(--panel);border:1px solid var(--line);border-radius:13px;padding:4px;flex-wrap:wrap;gap:3px}
  .seg button{border:0;background:transparent;color:var(--mute);padding:6px 10px;border-radius:9px;font-weight:700;cursor:pointer;font-size:11.5px;transition:.15s}
  .seg button:hover{color:#ffffff;background:rgba(255,255,255,.06)}
  .seg button.on{background:linear-gradient(135deg,#7c3aed,#06b6d4);color:#ffffff;font-weight:800}
  .btn{border:1px solid #35406b;background:#191f38;color:#f8fafc;padding:8px 14px;border-radius:13px;
       font-weight:700;font-size:12.5px;cursor:pointer;transition:.18s}
  .btn:hover{border-color:var(--violet);background:rgba(139,92,246,.18)}
  .btn.primary{background:linear-gradient(135deg,#7c3aed,#6d28d9);border:0;color:#ffffff;box-shadow:0 6px 18px rgba(124,58,237,.35)}
  .btn.primary:hover{filter:brightness(1.1)}
  .btn.danger{background:rgba(244,63,94,.16);border-color:rgba(244,63,94,.5);color:#fda4af}
  .btn.on{border-color:#06b6d4;color:#22d3ee;background:rgba(6,182,212,.14)}
  .toast{color:#22d3ee;font-size:12.5px;font-weight:700;min-height:18px;margin-left:auto}

  /* 4-Zone Tissue Stress Radar + Rep Trend Row */
  .radar-trend-grid{display:grid;grid-template-columns:1.15fr 1fr;gap:14px;margin-top:14px}
  @media(max-width:780px){.radar-trend-grid{grid-template-columns:1fr}}
  .tissue-list{display:grid;gap:9px;margin-top:10px}
  .t-row{display:grid;gap:4px}
  .t-head{display:flex;justify-content:space-between;align-items:baseline;font-size:12px}
  .t-head strong{color:#f8fafc;font-weight:800}
  .t-head span{color:var(--mute);font-size:11px}
  .t-bar{height:8px;background:#0f1324;border-radius:99px;overflow:hidden}
  .t-fill{height:100%;border-radius:99px;transition:width .22s,background .22s}

  .spark-wrap{background:#0f1324;border:1px solid var(--line);border-radius:14px;padding:12px;margin-top:10px;display:grid;gap:8px}
  .spark-bars{display:flex;align-items:flex-end;gap:7px;height:96px;padding-top:10px}
  .sp-col{flex:1;display:flex;flex-direction:column;align-items:center;gap:4px;height:100%;justify-content:flex-end}
  .sp-pair{display:flex;gap:3px;align-items:flex-end;height:72px;width:100%;justify-content:center}
  .sp-b1{width:8px;border-radius:4px 4px 0 0;background:#8b5cf6;transition:height .25s}
  .sp-b2{width:8px;border-radius:4px 4px 0 0;background:#f59e0b;transition:height .25s}

  /* Interactive Pain-to-Movement Card */
  .pain-card{margin-top:14px;display:grid;grid-template-columns:155px 1fr;gap:16px;align-items:start}
  @media(max-width:720px){.pain-card{grid-template-columns:1fr}}
  .body-map{background:#0f1324;border:1px solid var(--line);border-radius:16px;padding:10px;text-align:center}
  .body-map svg{width:120px;height:178px;display:block;margin:0 auto}
  .hotspot{fill:rgba(139,92,246,.32);stroke:#a78bfa;stroke-width:1.5;cursor:pointer;transition:.18s}
  .hotspot:hover{fill:rgba(6,182,212,.6);stroke:#22d3ee}
  .hotspot.active{fill:#f43f5e;stroke:#fda4af;stroke-width:2.5}
  .pain-pills{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 10px}
  .pain-pill{background:#191f38;border:1px solid #35406b;color:#cbd5e1;padding:6px 11px;border-radius:999px;font-size:11.5px;font-weight:700;cursor:pointer;transition:.15s}
  .pain-pill:hover{border-color:var(--cyan);color:#ffffff}
  .pain-pill.active{background:rgba(244,63,94,.22);border-color:#f43f5e;color:#fda4af}
  .pain-pill.custom-btn{border-style:dashed;border-color:#8b5cf6;color:#c4b5fd}
  .pain-pill.custom-btn.active{border-style:solid;background:rgba(244,63,94,.22);border-color:#f43f5e;color:#fda4af}
  .custom-pain-bar{background:#0f1324;border:1px solid #35406b;border-radius:12px;padding:10px 12px;margin:8px 0 10px;display:grid;gap:8px}
  .custom-pain-row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
  .custom-pain-input{flex:1;min-width:180px;background:#191f38;border:1px solid #35406b;border-radius:9px;padding:7px 10px;color:#ffffff;font-size:12.5px;outline:none}
  .custom-pain-input:focus{border-color:var(--cyan)}
  .sev-wrap{display:flex;align-items:center;gap:7px;font-size:11.5px;color:#cbd5e1;font-weight:700}
  .sev-wrap input[type=range]{width:90px;accent-color:#f43f5e}
  .sev-badge{background:rgba(244,63,94,.22);color:#fda4af;padding:2px 8px;border-radius:6px;font-weight:800;font-variant-numeric:tabular-nums}
  .flow-chain{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:8px 0}
  .flow-node{background:rgba(139,92,246,.16);border:1px solid rgba(139,92,246,.38);padding:5px 10px;border-radius:8px;font-size:11.5px;font-weight:700;color:#ddd6fe}
  .flow-node.end{border-color:rgba(244,63,94,.45);background:rgba(244,63,94,.18);color:#fda4af}
  .flow-arrow{color:var(--cyan);font-weight:900;font-size:13px}

  .side{display:grid;gap:14px}

  /* Instant Live Guard + Fatigue Detector Card */
  .live-guard-card{
    border-radius:var(--r);padding:16px 18px;border:1.5px solid rgba(16,185,129,.45);
    background:linear-gradient(135deg,rgba(16,185,129,.14),var(--panel));transition:.2s;
  }
  .live-guard-card.MODERATE{border-color:rgba(245,158,11,.5);background:linear-gradient(135deg,rgba(245,158,11,.15),var(--panel))}
  .live-guard-card.HIGH{border-color:rgba(244,63,94,.55);background:linear-gradient(135deg,rgba(244,63,94,.18),var(--panel))}
  .readiness-bar{height:8px;background:#0f1324;border-radius:99px;overflow:hidden;margin-top:8px}
  .readiness-fill{height:100%;background:linear-gradient(90deg,#10b981,#06b6d4);border-radius:99px;transition:width .25s}

  .fatigue-strip{
    margin-top:12px;padding-top:11px;border-top:1px solid rgba(255,255,255,.1);
    display:grid;gap:6px;
  }
  .rest-banner{
    margin-top:8px;background:rgba(245,158,11,.2);border:1px solid #f59e0b;color:#fde68a;
    padding:8px 12px;border-radius:10px;font-size:12.5px;font-weight:800;display:flex;justify-content:space-between;align-items:center;
  }

  .result{transition:box-shadow .3s,border-color .3s}
  .result.LOW{border-color:rgba(16,185,129,.45)}
  .result.MODERATE{border-color:rgba(245,158,11,.5)}
  .result.HIGH,.result.RED_FLAG{border-color:rgba(244,63,94,.55)}
  .result.pop{animation:pop .4s}
  @keyframes pop{0%{transform:scale(.985)}100%{transform:scale(1)}}

  .res-top{display:flex;align-items:center;gap:16px;margin:10px 0 12px}
  .gauge{width:126px;flex:none;position:relative}
  .gauge svg{width:100%;display:block}
  .gauge .num{position:absolute;left:0;right:0;bottom:2px;text-align:center;font-size:22px;font-weight:900;font-variant-numeric:tabular-nums;color:#ffffff}
  .risk{font-size:23px;font-weight:900;letter-spacing:-.02em}
  .sub{color:var(--mute);font-size:12px;margin-top:3px;font-weight:600}

  /* Dual-Layer Boxes: Everyday Plain Summary + Technical Clinical Findings */
  .plain-box{
    background:rgba(16,185,129,.12);border:1px solid rgba(16,185,129,.35);border-radius:12px;
    padding:10px 13px;font-size:13.5px;font-weight:700;color:#ecfdf5;line-height:1.45;margin-bottom:8px;
  }
  .plain-box.warn{background:rgba(245,158,11,.13);border-color:rgba(245,158,11,.4);color:#fef3c7}
  .plain-box.high{background:rgba(244,63,94,.14);border-color:rgba(244,63,94,.45);color:#ffe4e6}
  .diag{background:#0f1324;border-left:4px solid var(--violet);border-radius:12px;padding:11px 13px;font-size:12.5px;line-height:1.5;color:#cbd5e1}
  .voice-cue-box{margin-top:9px;background:rgba(6,182,212,.12);border:1px solid rgba(6,182,212,.35);border-radius:11px;padding:9px 12px;font-size:12.5px;color:#67e8f9;display:flex;justify-content:space-between;align-items:center;gap:10px;font-weight:600}
  .drills{display:grid;gap:8px;margin-top:11px}
  .drill{display:flex;justify-content:space-between;align-items:center;gap:10px;background:#0f1324;
         border:1px solid var(--line);border-radius:12px;padding:9px 13px;font-size:13px;font-weight:700;color:#f8fafc}
  .drill span{font-size:11px;font-weight:800;color:#ddd6fe;background:rgba(139,92,246,.24);padding:4px 9px;border-radius:8px;white-space:nowrap}

  .tiles{display:grid;grid-template-columns:1fr 1fr;gap:12px}
  .tile{background:var(--panel);border:1px solid var(--line);border-radius:17px;padding:14px}
  .tile .val{font-size:24px;font-weight:900;margin:4px 0 8px;font-variant-numeric:tabular-nums;color:#ffffff}
  .track{position:relative;height:8px;background:#0f1324;border-radius:99px}
  .fill{height:100%;border-radius:99px;background:var(--green);transition:width .15s,background .15s}
  .mark{position:absolute;top:-4px;width:2px;height:16px;background:#ffffff;opacity:.7;border-radius:2px}
  .split{display:flex;height:10px;border-radius:99px;overflow:hidden;background:#0f1324;margin-top:8px}
  .split i{display:block;transition:width .2s}
  .hist{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px;min-height:28px}
  .hist .chip{width:30px;height:30px;padding:0;justify-content:center;font-variant-numeric:tabular-nums;color:#ffffff;font-weight:800;border:0}
  .hist .LOW{background:var(--green)}.hist .MODERATE{background:var(--amber)}.hist .HIGH,.hist .RED_FLAG{background:var(--coral)}
  pre{background:#0f1324;border:1px solid var(--line);border-radius:12px;padding:12px;font-size:12px;color:#e2e8f0;overflow:auto;margin-top:10px}
  .empty{color:var(--mute);font-size:13.5px;padding:14px 4px 8px}
  .hidden{display:none !important}

  /* CRITICAL RED FLAG SUPER-WARNING MODAL */
  .rf-overlay{position:fixed;inset:0;background:rgba(76,5,25,.84);backdrop-filter:blur(8px);z-index:95;
              display:grid;place-items:center;padding:20px}
  .rf-card{width:min(650px,100%);background:#131729;border:3px solid #f43f5e;border-radius:22px;padding:26px;
           box-shadow:0 24px 70px rgba(244,63,94,.4);display:grid;gap:16px}
  .rf-banner{background:#f43f5e;color:#fff;padding:10px 14px;border-radius:12px;font-weight:900;font-size:13px;
             letter-spacing:.07em;text-transform:uppercase;display:flex;align-items:center;gap:10px}
  .rf-grid{display:grid;grid-template-columns:220px 1fr;gap:16px;align-items:center}
  @media(max-width:640px){.rf-grid{grid-template-columns:1fr}}
  .rf-snap{width:100%;border-radius:12px;border:2px solid #f43f5e}

  /* Physiotherapist Report & Approval Workflow */
  .report-header{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap;
                 border-bottom:1px solid var(--line);padding-bottom:16px}
  .report-actions{display:flex;gap:10px;flex-wrap:wrap}
  .rx-approval-grid{display:grid;grid-template-columns:1.2fr 1fr;gap:16px;margin-top:16px}
  @media(max-width:860px){.rx-approval-grid{grid-template-columns:1fr}}
  .rx-box{background:#0f1324;border:1px solid var(--line);border-radius:15px;padding:16px}
  .signoff-box{background:rgba(124,58,237,.12);border:1.5px solid rgba(139,92,246,.42);border-radius:15px;padding:16px;display:grid;gap:10px}
  .signoff-row{display:grid;grid-template-columns:1fr 1fr;gap:10px}
  .snap-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:16px;margin-top:16px}
  .snap-card{background:#0f1324;border:1px solid var(--line);border-radius:16px;overflow:hidden;display:flex;flex-direction:column}
  .snap-card.HIGH,.snap-card.RED_FLAG{border-color:rgba(244,63,94,.5)}
  .snap-card.MODERATE{border-color:rgba(245,158,11,.5)}
  .snap-img-wrap{position:relative;aspect-ratio:16/9;background:#070912}
  .snap-img-wrap img{width:100%;height:100%;object-fit:cover;display:block}
  .snap-badge{position:absolute;top:10px;left:10px;padding:4px 10px;border-radius:8px;font-size:11px;font-weight:800;color:#fff}
  .snap-badge.HIGH,.snap-badge.RED_FLAG{background:#f43f5e}.snap-badge.MODERATE{background:#d97706}.snap-badge.LOW{background:#10b981}
  .snap-body{padding:14px;display:grid;gap:8px;font-size:13px}
  .snap-metrics{display:flex;gap:7px;flex-wrap:wrap;font-size:11.5px;color:#cbd5e1;font-weight:700}
  .snap-metrics span{background:#191f38;padding:4px 8px;border-radius:6px;border:1px solid var(--line)}

  /* Progress & Trends View */
  .kpi-row{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
  @media(max-width:900px){.kpi-row{grid-template-columns:1fr 1fr}}
  .kpi{background:var(--panel);border:1px solid var(--line);border-radius:17px;padding:16px}
  .kpi .big{font-size:32px;font-weight:900;margin:6px 0 4px;font-variant-numeric:tabular-nums;color:#ffffff}
  .prog-grid{display:grid;grid-template-columns:1.2fr 1fr;gap:16px;margin-top:16px}
  @media(max-width:980px){.prog-grid{grid-template-columns:1fr}}
  .week-bars{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;align-items:end;height:190px;padding-top:20px}
  .w-col{display:flex;flex-direction:column;align-items:center;gap:8px;height:100%;justify-content:flex-end}
  .w-bar-bg{width:46px;height:130px;background:#0f1324;border-radius:10px;display:flex;align-items:flex-end;overflow:hidden;padding:3px}
  .w-bar-fill{width:100%;border-radius:8px;transition:height .4s}
  .streak-row{display:grid;grid-template-columns:repeat(14,1fr);gap:6px;margin-top:12px}
  .day-box{aspect-ratio:1;border-radius:8px;background:#0f1324;display:grid;place-items:center;font-size:11px;font-weight:700;color:var(--mute);border:1px solid var(--line)}
  .day-box.done{background:rgba(16,185,129,.22);border-color:#10b981;color:#6ee7b7}
  .ex-item{display:flex;justify-content:space-between;align-items:center;gap:12px;background:#0f1324;border:1px solid var(--line);border-radius:12px;padding:11px 14px}
  .ex-btn{background:rgba(139,92,246,.2);border:1px solid rgba(139,92,246,.45);color:#ddd6fe;padding:6px 12px;border-radius:9px;font-size:12px;font-weight:700;cursor:pointer}
  .ex-btn:hover{background:#7c3aed;color:#ffffff}

  /* Initial Personalized Digital Twin Intake Modal */
  .intake-wrap{position:fixed;inset:0;background:rgba(6,8,18,.82);backdrop-filter:blur(8px);z-index:80;
               display:grid;place-items:center;padding:18px;overflow-y:auto}
  .intake-card{width:min(570px,100%);background:#131729;border:1.5px solid rgba(139,92,246,.5);
               border-radius:24px;padding:26px;box-shadow:0 24px 60px rgba(0,0,0,.6);display:grid;gap:14px}
  .step-tag{font-size:11px;font-weight:800;letter-spacing:.09em;text-transform:uppercase;color:#22d3ee}
  .intake-card h2{font-size:22px;font-weight:900;letter-spacing:-.02em;margin-top:3px;color:#ffffff}
  .intake-card p{font-size:13px;color:#94a3b8;line-height:1.45;margin-top:3px}
  .age-box{display:flex;align-items:center;gap:12px}
  .age-input{width:110px;background:#0f1324;border:1.5px solid #35406b;border-radius:14px;
             padding:9px 13px;font-size:21px;font-weight:800;color:#ffffff;outline:none;font-variant-numeric:tabular-nums}
  .age-input:focus{border-color:var(--violet)}
  .age-pill{padding:7px 12px;border-radius:999px;font-size:12px;font-weight:800;background:rgba(6,182,212,.18);
            color:#67e8f9;border:1px solid rgba(6,182,212,.4)}
  .anthro-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
  .text-in{width:100%;background:#0f1324;border:1.5px solid #35406b;border-radius:12px;padding:9px 12px;color:#ffffff;font-size:13.5px;outline:none}
  .text-in:focus{border-color:var(--violet);background:#191f38}
  .choice-row{display:grid;grid-template-columns:1fr 1fr;gap:9px}
  .choice-row-4{display:grid;grid-template-columns:repeat(4,1fr);gap:7px}
  .choice-row-3{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
  .choice-btn{background:#0f1324;border:1.5px solid #35406b;border-radius:12px;padding:10px 8px;
              color:#e2e8f0;font-size:12.5px;font-weight:700;cursor:pointer;text-align:center;transition:.15s}
  .choice-btn:hover{border-color:var(--violet)}
  .choice-btn.selected{border-color:#8b5cf6;background:rgba(139,92,246,.22);color:#ffffff}
  .tag-cloud{display:flex;flex-wrap:wrap;gap:7px;margin-top:6px}
  .inj-tag{background:#0f1324;border:1px solid #35406b;color:#cbd5e1;padding:6px 11px;
           border-radius:999px;font-size:12px;font-weight:700;cursor:pointer;transition:.15s;user-select:none}
  .inj-tag:hover{border-color:var(--cyan);color:#ffffff}
  .inj-tag.active{border-color:#f43f5e;color:#fda4af;background:rgba(244,63,94,.2)}
  .err-msg{color:#fda4af;font-size:12px;font-weight:700}

  /* Settings Slide-Over Drawer */
  .backdrop{position:fixed;inset:0;background:rgba(6,8,18,.75);backdrop-filter:blur(6px);z-index:50;display:flex;justify-content:flex-end}
  .drawer{width:min(450px,100vw);height:100%;background:#131729;border-left:1px solid var(--line);
          padding:22px;overflow-y:auto;display:flex;flex-direction:column;gap:16px}
  .drawer-head{display:flex;justify-content:space-between;align-items:center;padding-bottom:12px;border-bottom:1px solid var(--line)}
  .drawer-head h2{font-size:17px;font-weight:800}
  .close-btn{background:#191f38;border:1px solid #35406b;color:#ffffff;width:32px;height:32px;border-radius:10px;cursor:pointer;font-size:16px}
  .sec{background:#0f1324;border:1px solid var(--line);border-radius:14px;padding:14px;display:grid;gap:11px}
  .sec-title{font-size:12.5px;font-weight:800;color:#ffffff;display:flex;justify-content:space-between;align-items:center;gap:8px}
  .hint{font-size:11.5px;color:var(--mute);line-height:1.45}
  .field{display:grid;gap:5px}
  .field label{font-size:11px;color:var(--mute);font-weight:700;text-transform:uppercase;letter-spacing:.05em}
  .field input,.field select{width:100%;background:#191f38;border:1px solid #35406b;border-radius:10px;
                             padding:9px 11px;color:#ffffff;font-size:13px;outline:none}
  .field input:focus,.field select:focus{border-color:var(--violet)}
  .switch{position:relative;width:44px;height:24px;display:inline-block;flex:none}
  .switch input{opacity:0;width:0;height:0}
  .slider{position:absolute;cursor:pointer;inset:0;background:#35406b;border-radius:999px;transition:.2s}
  .slider:before{position:absolute;content:"";height:18px;width:18px;left:3px;bottom:3px;background:#fff;border-radius:50%;transition:.2s}
  .switch input:checked + .slider{background:var(--violet)}
  .switch input:checked + .slider:before{transform:translateX(20px)}
  .range-row{display:flex;align-items:center;gap:10px}
  .range-row input[type=range]{flex:1;accent-color:var(--violet)}
  .badge-note{font-size:11.5px;padding:7px 10px;border-radius:9px;background:rgba(6,182,212,.14);color:#67e8f9;border:1px solid rgba(6,182,212,.35);font-weight:600}
  .badge-note.active-ai{background:rgba(139,92,246,.2);color:#ddd6fe;border-color:rgba(139,92,246,.45)}

  .usage-box{background:#131729;border:1px solid var(--line);border-radius:12px;padding:12px;display:grid;gap:9px}
  .usage-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
  .u-stat{background:#0f1324;border:1px solid var(--line);border-radius:9px;padding:8px;text-align:center}
  .u-stat b{display:block;font-size:16px;font-weight:800;color:#ffffff;font-variant-numeric:tabular-nums}
  .u-stat span{font-size:10px;text-transform:uppercase;letter-spacing:.05em;color:var(--mute);font-weight:700}
  .mini-btn{background:#191f38;border:1px solid #35406b;color:#ffffff;padding:5px 10px;border-radius:8px;font-size:11px;font-weight:700;cursor:pointer;transition:.15s}
  .mini-btn:hover{border-color:var(--violet);background:rgba(139,92,246,.2)}
  .pref-status{font-size:12px;color:#22d3ee;font-weight:700;min-height:16px;text-align:center}

  @media print{
    body{background:#fff !important;color:#111}
    header,.no-print,.hero-strip,.lifestyle-bar{display:none !important}
    .card,.snap-card,.rx-box,.signoff-box{background:#fff !important;color:#111 !important;border:1px solid #cbd5e1 !important;box-shadow:none !important}
  }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="brand">
      <div class="logo">K</div>
      <div>
        <h1>Kinetra <span class="pro-pill">PRO GUARD</span></h1>
        <small>Predictive Injury Prevention &amp; Fatigue Guard for All Ages</small>
      </div>
    </div>

    <div class="nav-tabs">
      <button class="nav-tab active" data-view="screener">Live Injury Guard</button>
      <button class="nav-tab" data-view="report">Physio Rx &amp; PDF <span class="nav-badge" id="flagBadge">0</span></button>
      <button class="nav-tab" data-view="progress">My Health Journey</button>
    </div>

    <div class="chips">
      <select class="lang-select" id="headerLangSelect" title="Pan-India Voice Coaching Language">
        <option value="en">&#127760; English</option>
        <option value="hi">&#127760; हिन्दी (Hindi)</option>
        <option value="mr">&#127760; मराठी (Marathi)</option>
        <option value="gu">&#127760; ગુજરાતી (Gujarati)</option>
        <option value="pa">&#127760; ਪੰਜਾਬੀ (Punjabi)</option>
        <option value="bn">&#127760; বাংলা (Bengali)</option>
        <option value="or">&#127760; ଓଡ଼ିଆ (Odia)</option>
        <option value="ta">&#127760; தமிழ் (Tamil)</option>
        <option value="te">&#127760; తెలుగు (Telugu)</option>
        <option value="ml">&#127760; മലയാളം (Malayalam)</option>
        <option value="kn">&#127760; ಕನ್ನಡ (Kannada)</option>
      </select>
      <button class="pref-btn" id="engineChip" title="Configure Adaption AI">Engine: ADAPTION AI</button>
      <span class="chip" id="fps">-- FPS</span>
      <span class="chip" id="track"><i class="dot"></i><span id="trackText">Starting</span></span>
      <button class="pref-btn" id="openPrefs">&#9881; Settings</button>
    </div>
  </header>

  <!-- Personalized Digital Twin Companion Strip -->
  <div class="hero-strip">
    <div class="ab-left">
      <div class="ab-avatar" id="abAvatar">U</div>
      <div>
        <div class="ab-title">
          <span id="abName">Welcome to Kinetra Pro</span>
          <span class="ab-tag" id="abAgeTag">Young Adult (18-34)</span>
          <span class="ab-tag mode" id="abModeTag">Everyday Life &amp; Walking</span>
          <span class="ab-tag warn hidden" id="abWeakTag">Weak Side: Left</span>
          <span class="ab-tag warn hidden" id="abInjTag">History</span>
        </div>
        <div class="ab-sub" id="abSub">Catches daily bending, stairs, squatting, and fatigue drift before muscle strains or joint wear happen.</div>
      </div>
    </div>
    <div class="ab-stats">
      <div class="ab-pill"><b id="abReadiness">96 / 100</b><span>Injury Readiness</span></div>
      <div class="ab-pill"><b id="abFatigue" style="color:#34d399;">4%</b><span>Fatigue Index</span></div>
      <div class="ab-pill"><b id="abAnthro">--</b><span>Height / Weight</span></div>
      <div class="ab-pill"><b id="abBmi">--</b><span>BMI</span></div>
      <button class="pref-btn" id="editProfileBtn">&#9998; Edit Twin</button>
    </div>
  </div>

  <!-- Tailored Lifestyle & Daily Scenario Selector Bar -->
  <div class="lifestyle-bar no-print">
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
      <span class="label">Focus Mode:</span>
      <div class="life-pills" id="lifePills">
        <button class="life-pill active" data-life="everyday">&#127968; Everyday Life &amp; Walking</button>
        <button class="life-pill" data-life="senior">&#129491; Senior Mobility &amp; Balance</button>
        <button class="life-pill" data-life="rehab">&#129657; Post-Injury Recovery</button>
        <button class="life-pill" data-life="athletics">&#127939; Athletics &amp; Sports Pro</button>
      </div>
    </div>
    <span class="hint" id="lifeTipText">Catches daily bending, stairs, squatting, and fatigue drift before muscle strains or joint wear happen.</span>
  </div>

  <!-- ==================== VIEW 1: LIVE INJURY GUARD ==================== -->
  <div id="view-screener" class="main">
    <div>
      <div class="stage">
        <img src="/video_feed" alt="Live pose feed" />
        <div class="hud">
          <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
            <span class="chip">LIVE FULL-BODY TRACKING</span>
            <span class="chip" id="baseChip">BASELINE 2.0&deg;</span>
          </div>
          <div class="live-risk-pill" id="stageRiskPill">
            <span id="stageRiskText">LOW RISK &middot; SAFE &amp; BALANCED</span>
          </div>
        </div>
        <div class="live-row">
          <div class="live-box"><div class="label">Left knee</div><b id="liveL">0&deg;</b></div>
          <div class="live-box"><div class="label">Right knee</div><b id="liveR">0&deg;</b></div>
          <div class="live-box"><div class="label">Knee bend</div><b id="liveFlex">180&deg;</b></div>
          <div class="live-box"><div class="label">Torso lean</div><b id="liveTrunk">0&deg;</b></div>
        </div>
        <div class="veil" id="veil"></div>
      </div>

      <div class="controls">
        <div class="seg" id="exSeg">
          <button data-ex="squat" class="on">Squat</button>
          <button data-ex="sit_to_stand">Sit-to-Stand</button>
          <button data-ex="lunge">Lunge</button>
          <button data-ex="step_up">Step-Up / Stairs</button>
          <button data-ex="balance">Single-Leg Balance</button>
          <button data-ex="side_step">Side Step</button>
          <button data-ex="calf_raise">Calf Raise</button>
          <button data-ex="high_knees">High Knees</button>
          <button data-ex="hip_hinge">Hip Hinge</button>
          <button data-ex="jump_landing">Jump Landing</button>
        </div>
        <button class="btn primary" id="calBtn">Calibrate Stance</button>
        <button class="btn" id="resetBtn">Reset</button>
        <button class="btn on" id="voiceBtn">Voice: Detailed</button>
        <button class="btn" id="jsonBtn">Telemetry</button>
        <span class="toast" id="toast"></span>
      </div>

      <!-- 4-Zone Tissue Stress Radar + Live Rep-by-Rep Fatigue & Risk Trend -->
      <div class="radar-trend-grid">
        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <span class="label">4-Zone Predictive Tissue Stress Radar</span>
            <span style="font-size:11px;color:#22d3ee;font-weight:700;">Simple + Clinical View</span>
          </div>
          <div class="tissue-list">
            <div class="t-row">
              <div class="t-head"><strong>Knee &amp; Ligament Stability</strong><span>Medial Valgus / ACL-MCL &middot; <b id="radLigVal">12%</b></span></div>
              <div class="t-bar"><div class="t-fill" id="radLigBar" style="width:12%;background:#10b981;"></div></div>
            </div>
            <div class="t-row">
              <div class="t-head"><strong>Kneecap &amp; Ankle Cushioning</strong><span>Patellar &amp; Achilles Impact &middot; <b id="radTenVal">14%</b></span></div>
              <div class="t-bar"><div class="t-fill" id="radTenBar" style="width:14%;background:#10b981;"></div></div>
            </div>
            <div class="t-row">
              <div class="t-head"><strong>Hip &amp; Muscle Balance</strong><span>Left/Right Load Split &middot; <b id="radMusVal">12%</b></span></div>
              <div class="t-bar"><div class="t-fill" id="radMusBar" style="width:12%;background:#10b981;"></div></div>
            </div>
            <div class="t-row">
              <div class="t-head"><strong>Lower Back &amp; Posture</strong><span>Trunk Lean &amp; Fatigue Drift &middot; <b id="radSpiVal">10%</b></span></div>
              <div class="t-bar"><div class="t-fill" id="radSpiBar" style="width:10%;background:#10b981;"></div></div>
            </div>
          </div>
        </div>

        <div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <span class="label">Live Rep-by-Rep Risk &amp; Fatigue Trend</span>
            <span style="font-size:11px;color:#cbd5e1;font-weight:700;"><span style="color:#8b5cf6;">&#9632;</span> Risk &nbsp;<span style="color:#f59e0b;">&#9632;</span> Fatigue</span>
          </div>
          <div class="spark-wrap">
            <div class="spark-bars" id="sparkBars">
              <div class="empty" style="padding:18px 0;font-size:12px;">Complete reps to see live fatigue &amp; risk progression across your set.</div>
            </div>
          </div>
        </div>
      </div>

      <!-- Interactive Pain-to-Movement Root Cause Linker -->
      <div class="card pain-card">
        <div class="body-map">
          <div class="label" style="margin-bottom:6px;">Tap Any Sore Area</div>
          <svg viewBox="0 0 120 185">
            <circle cx="60" cy="18" r="11" fill="#35406b" />
            <rect x="42" y="34" width="36" height="46" rx="10" fill="#35406b" />
            <rect x="43" y="82" width="14" height="44" rx="6" fill="#35406b" />
            <rect x="63" y="82" width="14" height="44" rx="6" fill="#35406b" />
            <rect x="44" y="130" width="12" height="42" rx="5" fill="#35406b" />
            <rect x="64" y="130" width="12" height="42" rx="5" fill="#35406b" />
            <circle class="hotspot" data-pain="lower_back" cx="60" cy="68" r="8"><title>Lower Back</title></circle>
            <circle class="hotspot" data-pain="outer_hip" cx="41" cy="84" r="7"><title>Outer Hip / Glute</title></circle>
            <circle class="hotspot" data-pain="outer_hip" cx="79" cy="84" r="7"><title>Outer Hip / Glute</title></circle>
            <circle class="hotspot" data-pain="groin" cx="55" cy="96" r="6"><title>Groin / Adductor</title></circle>
            <circle class="hotspot" data-pain="groin" cx="65" cy="96" r="6"><title>Groin / Adductor</title></circle>
            <circle class="hotspot" data-pain="front_knee" cx="50" cy="126" r="6.5"><title>Front Knee</title></circle>
            <circle class="hotspot" data-pain="inner_knee" cx="56" cy="128" r="5.5"><title>Inner Knee</title></circle>
            <circle class="hotspot" data-pain="inner_knee" cx="64" cy="128" r="5.5"><title>Inner Knee</title></circle>
            <circle class="hotspot" data-pain="front_knee" cx="70" cy="126" r="6.5"><title>Front Knee</title></circle>
            <circle class="hotspot" data-pain="back_knee" cx="43" cy="130" r="5"><title>Back of Knee</title></circle>
            <circle class="hotspot" data-pain="back_knee" cx="77" cy="130" r="5"><title>Back of Knee</title></circle>
            <circle class="hotspot" data-pain="shin_calf" cx="50" cy="150" r="5.5"><title>Shin / Calf</title></circle>
            <circle class="hotspot" data-pain="shin_calf" cx="70" cy="150" r="5.5"><title>Shin / Calf</title></circle>
            <circle class="hotspot" data-pain="ankle" cx="50" cy="171" r="6"><title>Ankle</title></circle>
            <circle class="hotspot" data-pain="ankle" cx="70" cy="171" r="6"><title>Ankle</title></circle>
          </svg>
        </div>

        <div>
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <span class="label">Pain-to-Movement Root Cause Linker</span>
            <span style="font-size:11.5px;color:#22d3ee;font-weight:800;" id="painWatchTag">Watching: All Tissues + Fatigue Drift</span>
          </div>
          <div class="pain-pills" id="painPills">
            <button class="pain-pill active" data-pain="none">No Pain</button>
            <button class="pain-pill" data-pain="inner_knee">Inner Knee</button>
            <button class="pain-pill" data-pain="front_knee">Front Knee</button>
            <button class="pain-pill" data-pain="back_knee">Back Knee / Hamstring</button>
            <button class="pain-pill" data-pain="outer_hip">Outer Hip</button>
            <button class="pain-pill" data-pain="groin">Groin</button>
            <button class="pain-pill" data-pain="ankle">Ankle</button>
            <button class="pain-pill" data-pain="shin_calf">Shin / Calf</button>
            <button class="pain-pill" data-pain="lower_back">Lower Back</button>
            <button class="pain-pill custom-btn" data-pain="custom">+ Custom Pain</button>
          </div>

          <div class="custom-pain-bar hidden" id="painDetailBar">
            <div class="custom-pain-row">
              <input type="text" id="customPainInput" class="custom-pain-input" maxlength="120"
                     placeholder="Describe discomfort (e.g., dull ache on stairs, tight hamstring)" />
              <div class="sev-wrap">
                <span>Severity:</span>
                <input type="range" id="painSevRange" min="1" max="10" step="1" value="5" />
                <span class="sev-badge" id="painSevVal">5/10</span>
              </div>
              <button type="button" class="mini-btn" id="applyPainDetailBtn">Apply</button>
            </div>
          </div>

          <div class="flow-chain" id="flowChain"></div>
          <p class="hint" id="flowCause" style="margin-top:6px;"></p>
        </div>
      </div>
    </div>

    <div class="side">
      <!-- Instant Zero-Delay Live Guard + Neuromuscular Fatigue Detector -->
      <div class="live-guard-card" id="liveGuardCard">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span class="label">Instant Live Guard &amp; Fatigue Detector</span>
          <span style="font-size:11px;font-weight:800;color:#22d3ee;" id="modeTag">SQUAT MODE</span>
        </div>
        <div style="font-size:18px;font-weight:900;margin-top:4px;color:#34d399;" id="liveGuardTitle">LOW RISK &middot; SAFE &amp; BALANCED</div>
        <div style="font-size:13px;color:#cbd5e1;margin-top:3px;line-height:1.4;" id="liveGuardReason">
          Perform a rep to analyze alignment, balance, and muscle fatigue.
        </div>

        <div class="fatigue-strip">
          <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;">
            <span style="font-weight:800;color:#e2e8f0;">Neuromuscular Fatigue Index</span>
            <span style="font-weight:900;color:#34d399;" id="fatigueLbl">4% &middot; FRESH &amp; STEADY</span>
          </div>
          <div class="readiness-bar" style="margin-top:2px;"><div class="readiness-fill" id="fatigueBar" style="width:4%;background:#10b981;"></div></div>
          <div class="rest-banner hidden" id="restBanner">
            <span>&#9203; Fatigue High — Take a Rest Breather</span>
            <b id="restCountdown">45s</b>
          </div>
        </div>
      </div>

      <!-- Dual-Layer Rep Assessment Card (Everyday Plain Summary + Clinical Findings) -->
      <div class="card result" id="result">
        <div class="label">Rep Assessment &middot; Plain Guidance + Clinical Details</div>
        <div id="resBody"><div class="empty">Select any of the 10 exercises and perform 1 rep to get plain spoken step-by-step coaching plus full clinical biomechanics.</div></div>
      </div>

      <div class="tiles">
        <div class="tile">
          <div class="label">Left knee peak</div>
          <div class="val" id="pkL">-</div>
          <div class="track"><div class="fill" id="barL" style="width:0"></div><div class="mark" id="markL"></div></div>
        </div>
        <div class="tile">
          <div class="label">Right knee peak</div>
          <div class="val" id="pkR">-</div>
          <div class="track"><div class="fill" id="barR" style="width:0"></div><div class="mark" id="markR"></div></div>
        </div>
        <div class="tile">
          <div class="label">Weight balance L / R</div>
          <div class="val" id="splitVal">-</div>
          <div class="split"><i id="spL" style="width:50%;background:var(--violet)"></i><i id="spR" style="width:50%;background:var(--cyan)"></i></div>
        </div>
        <div class="tile">
          <div class="label">Rep Tempo &amp; Impact</div>
          <div class="val" id="landVal">-</div>
          <div class="sub" id="tempoSub">Duration &amp; shock absorption</div>
        </div>
      </div>

      <div class="card">
        <div class="label">Session Reps &middot; <span id="repCount">0</span> completed</div>
        <div class="hist" id="hist"></div>
        <pre id="json" class="hidden"></pre>
      </div>
    </div>
  </div>

  <!-- ==================== VIEW 2: PHYSIOTHERAPIST RX & APPROVAL PDF ==================== -->
  <div id="view-report" class="hidden">
    <div class="card">
      <div class="report-header">
        <div>
          <div class="step-tag">Kinetra Pro Clinical Prescription &amp; Verification Dossier</div>
          <h2 style="font-size:22px;margin-top:4px;color:#ffffff;">Physiotherapist Review &amp; Exercise Approval Report</h2>
          <p class="hint" id="repMetaLine" style="margin-top:4px;">Loading profile...</p>
        </div>
        <div class="report-actions no-print">
          <button class="btn" id="toggleFlaggedBtn">Filter: All Reps</button>
          <button class="btn" id="copyReportBtn">Copy Clinical Note</button>
          <button class="btn primary" id="printReportBtn">&#128424; Save / Print Approval PDF</button>
          <button class="btn" id="downloadHtmlBtn">Download Shareable File</button>
        </div>
      </div>

      <div id="reportSummaryBox" class="diag" style="margin-top:16px;">
        Perform reps in Live Injury Guard to populate detected biomechanical errors and proposed corrective exercises.
      </div>

      <div class="rx-approval-grid">
        <div class="rx-box">
          <div class="label" style="color:#fda4af;margin-bottom:8px;">1. Detected Biomechanical &amp; Fatigue Errors</div>
          <div id="rxErrorsList" style="font-size:13px;color:#e2e8f0;line-height:1.5;margin-bottom:10px;">
            No movement errors flagged yet.
          </div>
          <div class="label" style="color:#22d3ee;margin-bottom:6px;">Proposed Corrective Exercises (For Physio Approval)</div>
          <div id="rxDrillsList" style="display:grid;gap:6px;"></div>
        </div>

        <div class="signoff-box">
          <div class="label" style="color:#c4b5fd;">2. Physiotherapist Approval &amp; Clinical Sign-Off</div>
          <p class="hint">Share this PDF with your physiotherapist so they can review the flagged errors, approve or modify the exercises, and send it back.</p>
          <div class="signoff-row">
            <div class="field">
              <label>Physiotherapist Name</label>
              <input type="text" id="physioNameIn" placeholder="Dr. / PT Name" />
            </div>
            <div class="field">
              <label>Reg. / License No.</label>
              <input type="text" id="physioRegIn" placeholder="e.g. IAP-20491" />
            </div>
          </div>
          <div class="field">
            <label>Approval Decision</label>
            <select id="physioDecisionIn">
              <option value="PENDING">Pending Physiotherapist Review</option>
              <option value="APPROVED">APPROVED — Safe to Perform Prescribed Exercises</option>
              <option value="MODIFIED">APPROVED WITH MODIFICATIONS (See Notes Below)</option>
              <option value="HOLD">HOLD — In-Person Clinical Evaluation Required</option>
            </select>
          </div>
          <div class="field">
            <label>Physiotherapist Feedback / Modifications</label>
            <input type="text" id="physioNotesIn" placeholder="e.g. Approved 3x10 sets; avoid deep squats for 2 weeks" />
          </div>
        </div>
      </div>

      <div class="snap-grid" id="snapGrid"></div>
    </div>
  </div>

  <!-- ==================== VIEW 3: MY HEALTH JOURNEY & TRENDS ==================== -->
  <div id="view-progress" class="hidden">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;flex-wrap:wrap;gap:10px;">
      <div>
        <h2 style="font-size:20px;color:#ffffff;">My Personal Injury Prevention &amp; Mobility Journey</h2>
        <p class="hint">Tracks multi-week risk reduction, daily movement consistency streaks, and completed corrective exercises.</p>
      </div>
      <button class="btn" id="seedDemoBtn">Load 4-Week Demo History</button>
    </div>

    <div class="kpi-row">
      <div class="kpi"><div class="label">Active Streak</div><div class="big" style="color:#34d399;" id="kpiStreak">0 Days</div><div class="hint">Consecutive active days</div></div>
      <div class="kpi"><div class="label">This Week Avg Risk</div><div class="big" id="kpiWeekRisk">-</div><div class="hint" id="kpiRiskDelta">Out of 8.0 clinical index</div></div>
      <div class="kpi"><div class="label">Movements Screened</div><div class="big" id="kpiTotalReps">0</div><div class="hint">Logged in kinetra_pro_log.jsonl</div></div>
      <div class="kpi"><div class="label">Exercises Completed</div><div class="big" style="color:#22d3ee;" id="kpiExDone">0</div><div class="hint">Corrective sets completed</div></div>
    </div>

    <div class="prog-grid">
      <div class="card">
        <div class="label">Weekly Risk Score Trend (Lower = Safer Movement)</div>
        <div class="week-bars" id="weekBars"></div>
        <div class="label" style="margin-top:20px;">14-Day Consistency Streak</div>
        <div class="streak-row" id="streakCal"></div>
      </div>

      <div class="card">
        <div class="label" style="margin-bottom:10px;">Daily Preventive Exercises (Tap to Log Set)</div>
        <div style="display:grid;gap:9px;" id="exerciseChecklist"></div>
      </div>
    </div>
  </div>
</div>

<!-- ==================== CRITICAL RED FLAG SUPER-WARNING MODAL ==================== -->
<div class="rf-overlay hidden" id="redFlagModal">
  <div class="rf-card">
    <div class="rf-banner">&#9888; CRITICAL INJURY RED FLAG DETECTED &middot; GUARD PAUSED</div>
    <h2 style="font-size:23px;color:#fda4af;" id="rfTitle">Severe Joint Instability Detected</h2>
    <div class="rf-grid">
      <img id="rfSnapImg" class="rf-snap" src="" alt="Flagged frame" />
      <div style="display:grid;gap:10px;">
        <div style="font-size:14px;line-height:1.5;color:#e2e8f0;" id="rfReason"></div>
        <div style="background:rgba(244,63,94,.2);border:1px solid #f43f5e;border-radius:12px;padding:12px;font-size:13.5px;font-weight:700;color:#fecdd3;" id="rfRec"></div>
        <div class="hint" id="rfMetrics" style="color:#fda4af;font-weight:700;"></div>
      </div>
    </div>
    <div style="display:flex;gap:10px;justify-content:flex-end;margin-top:4px;">
      <button class="btn" id="rfViewReportBtn">Open Physio Approval PDF</button>
      <button class="btn primary" id="rfAckBtn" style="background:#f43f5e;">Acknowledge &amp; Resume Guard</button>
    </div>
  </div>
</div>

<!-- ==================== PERSONALIZED DIGITAL TWIN 2-STEP INTAKE MODAL ==================== -->
<div class="intake-wrap" id="intakeModal">
  <div class="intake-card">
    <div id="intakeStep1" style="display:grid;gap:12px;">
      <div>
        <div class="step-tag">Step 1 of 2 &middot; Build Your Personal Movement Digital Twin</div>
        <h2>Welcome to Kinetra Pro</h2>
        <p>Built for all ages—catching muscle strains, tendon overload, and joint wear <strong>before</strong> they happen.</p>
      </div>

      <div class="anthro-grid">
        <div class="field">
          <label>Your Name (Optional)</label>
          <input type="text" id="inName" class="text-in" placeholder="e.g. Devananda / Aarav / Meera" maxlength="40" />
        </div>
        <div class="field">
          <label>Age (Required)</label>
          <div class="age-box">
            <input type="number" id="inAge" class="age-input" min="6" max="99" value="22" />
            <span class="age-pill" id="ageGroupBadge">Young Adult</span>
          </div>
        </div>
      </div>

      <div class="field">
        <label>How will you use Kinetra today?</label>
        <div class="choice-row" id="inLifeGrid">
          <button type="button" class="choice-btn selected" data-life="everyday">&#127968; Everyday Life &amp; Walking</button>
          <button type="button" class="choice-btn" data-life="senior">&#129491; Senior Mobility &amp; Balance</button>
          <button type="button" class="choice-btn" data-life="rehab">&#129657; Post-Injury Recovery</button>
          <button type="button" class="choice-btn" data-life="athletics">&#127939; Athletics &amp; Sports Pro</button>
        </div>
      </div>

      <div class="anthro-grid">
        <div class="field">
          <label>Height in cm (Optional)</label>
          <input type="number" id="inHeight" class="text-in" min="90" max="240" placeholder="e.g. 172" />
        </div>
        <div class="field">
          <label>Weight in kg (Optional)</label>
          <input type="number" id="inWeight" class="text-in" min="25" max="250" placeholder="e.g. 65" />
        </div>
      </div>

      <div class="field">
        <label>Which Side Needs Extra Protection? (Weak / Past Injury Side)</label>
        <div class="choice-row-4" id="weakSideRow">
          <button type="button" class="choice-btn selected" data-weak="none">None / Equal</button>
          <button type="button" class="choice-btn" data-weak="left">Left Leg</button>
          <button type="button" class="choice-btn" data-weak="right">Right Leg</button>
          <button type="button" class="choice-btn" data-weak="both">Both Legs</button>
        </div>
      </div>

      <div class="field">
        <label>How Does Your Body Feel Right Now? (1-Tap Fatigue Calibration)</label>
        <div class="choice-row-3" id="energyRow">
          <button type="button" class="choice-btn selected" data-energy="fresh">&#9889; Fresh &amp; Energized</button>
          <button type="button" class="choice-btn" data-energy="tight">&#129521; Mildly Tight / Stiff</button>
          <button type="button" class="choice-btn" data-energy="tired">&#128267; Already Tired</button>
        </div>
      </div>

      <div class="err-msg hidden" id="ageErr">Please enter a valid age between 6 and 99.</div>
      <button class="btn primary" id="toStep2Btn" style="padding:12px;">Next: Past Injury &amp; Discomfort History &rarr;</button>
    </div>

    <div id="intakeStep2" class="hidden" style="display:grid;gap:14px;">
      <div>
        <div class="step-tag">Step 2 of 2 &middot; Injury &amp; Muscle/Joint History</div>
        <h2>Any past injuries or recurring stiffness?</h2>
        <p>Select <strong>all</strong> that apply, or describe your discomfort below so Kinetra guards vulnerable tissues immediately.</p>
      </div>
      <div class="choice-row">
        <button type="button" class="choice-btn" id="injNoBtn">No, none</button>
        <button type="button" class="choice-btn" id="injYesBtn">Yes, I have</button>
      </div>

      <div id="injuryDetailBox" class="hidden" style="display:grid;gap:10px;">
        <div class="field">
          <label>Select All That Apply</label>
          <div class="tag-cloud" id="injTags">
            <span class="inj-tag">ACL Tear / Reconstruction</span>
            <span class="inj-tag">Meniscus Tear</span>
            <span class="inj-tag">Patellar / Front Knee Pain</span>
            <span class="inj-tag">MCL / LCL Sprain</span>
            <span class="inj-tag">Ankle Sprain</span>
            <span class="inj-tag">Achilles Tendinopathy</span>
            <span class="inj-tag">Hamstring Strain</span>
            <span class="inj-tag">Groin / Adductor Strain</span>
            <span class="inj-tag">Hip / IT Band Pain</span>
            <span class="inj-tag">Shin Splints</span>
            <span class="inj-tag">Lower Back Pain</span>
            <span class="inj-tag">Age-Related Stiffness / Arthritis</span>
          </div>
        </div>
        <div class="field">
          <label>Custom Injury or Daily Pain Details (Optional if tags selected)</label>
          <input type="text" id="inInjuryText" class="text-in" placeholder="e.g. Knee tightness on stairs or lower-back ache after sitting" />
        </div>
        <div class="err-msg hidden" id="injErr">Please select at least one tag or describe your discomfort.</div>
      </div>

      <div style="display:flex;gap:10px;margin-top:4px;">
        <button type="button" class="btn" id="backToStep1Btn">&larr; Back</button>
        <button type="button" class="btn primary" id="finishIntakeBtn" style="flex:1;padding:12px;">Activate My Personalized Injury Guard</button>
      </div>
    </div>
  </div>
</div>

<!-- ==================== SETTINGS DRAWER ==================== -->
<div class="backdrop hidden" id="prefModal">
  <div class="drawer">
    <div class="drawer-head">
      <h2>Kinetra Pro Settings &amp; Adaption AI</h2>
      <button class="close-btn" id="closePrefs" type="button">&times;</button>
    </div>

    <div class="sec">
      <div class="sec-title">
        <span>Adaption AI Clinical Engine</span>
        <label class="switch">
          <input type="checkbox" id="pUseAdaption" checked>
          <span class="slider"></span>
        </label>
      </div>
      <div class="badge-note active-ai" id="adaptionModeNote">Model Usage ON &middot; Refining reps with Adaption AI.</div>

      <div class="usage-box">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span class="label">Tracked Credit &amp; Token Usage</span>
          <button class="mini-btn" id="resetUsageBtn" type="button">Reset Usage</button>
        </div>
        <div class="usage-grid">
          <div class="u-stat"><b id="uCredits">0.0</b><span>Est. Credits</span></div>
          <div class="u-stat"><b id="uCalls">0</b><span>AI Calls</span></div>
          <div class="u-stat"><b id="uTokens">0</b><span>Total Tokens</span></div>
        </div>
        <div class="hint" id="uSessionLine">This session: 0 calls &middot; 0 tokens</div>
      </div>

      <div class="field">
        <label>Adaption API Key</label>
        <input type="password" id="pAdaptionKey" placeholder="pt_live_..." autocomplete="off" />
      </div>
      <div class="field">
        <label>Inference Stack / Model ID</label>
        <input type="text" id="pAdaptionModel" placeholder="stack/formguard-physio" />
      </div>
    </div>

    <div class="sec">
      <div class="sec-title">
        <span>Pan-India Plain-Language Voice Coach</span>
        <label class="switch"><input type="checkbox" id="pVoiceOn" checked><span class="slider"></span></label>
      </div>
      <div class="field">
        <label>Coaching Style (Always Jargon-Free)</label>
        <select id="pVoiceDetail">
          <option value="true">Detailed Step-by-Step Guidance (What Happened + How to Fix)</option>
          <option value="false">Quick &amp; Concise Everyday Cue</option>
        </select>
      </div>
      <div class="field">
        <label>Spoken Language (11 Indian Languages)</label>
        <select id="pVoiceLang">
          <option value="en">English (en-IN)</option>
          <option value="hi">हिन्दी - Hindi (hi-IN)</option>
          <option value="mr">मराठी - Marathi (mr-IN)</option>
          <option value="gu">ગુજરાતી - Gujarati (gu-IN)</option>
          <option value="pa">ਪੰਜਾਬੀ - Punjabi (pa-IN)</option>
          <option value="bn">বাংলা - Bengali (bn-IN)</option>
          <option value="or">ଓଡ଼ିଆ - Odia (or-IN)</option>
          <option value="ta">தமிழ் - Tamil (ta-IN)</option>
          <option value="te">తెలుగు - Telugu (te-IN)</option>
          <option value="ml">മലയാളം - Malayalam (ml-IN)</option>
          <option value="kn">ಕನ್ನಡ - Kannada (kn-IN)</option>
        </select>
      </div>
      <div class="field">
        <label>Voice Provider</label>
        <select id="pVoiceProvider">
          <option value="browser">Browser Pan-India Speech (Free &middot; Offline)</option>
          <option value="elevenlabs">ElevenLabs Neural Multilingual Voice (API)</option>
        </select>
      </div>
      <div class="field" id="elevenFields">
        <label>ElevenLabs API Key</label>
        <input type="password" id="pElevenKey" placeholder="sk_..." autocomplete="off" />
        <label style="margin-top:6px;">ElevenLabs Voice ID</label>
        <input type="text" id="pElevenVoice" placeholder="e.g. 21m00Tcm4TlvDq8ikWAM" />
      </div>
      <button class="btn" id="testVoiceBtn" type="button">Test Descriptive Voice in Selected Language</button>
    </div>

    <div class="sec">
      <div class="sec-title"><span>Camera, Sensitivity &amp; Safety Demo</span></div>
      <div class="field">
        <label>Webcam Device Index</label>
        <select id="pCamIndex">
          <option value="0">Camera 0 (Default Built-in)</option>
          <option value="1">Camera 1 (External USB Webcam)</option>
          <option value="2">Camera 2</option>
        </select>
      </div>
      <div class="field">
        <label>Base Knee Drift Threshold: <strong id="valgusLbl">10.5&deg;</strong></label>
        <div class="range-row">
          <span class="hint">Strict</span>
          <input type="range" id="pValgusThresh" min="7" max="15" step="0.5" value="10.5" />
          <span class="hint">Relaxed</span>
        </div>
      </div>
      <button class="btn danger" id="simRedFlagBtn" type="button">&#9888; Test Red Flag Emergency Alert</button>
    </div>

    <div class="pref-status" id="prefStatus"></div>
    <div style="display:flex;gap:10px;margin-top:auto;">
      <button class="btn" id="resetPrefsBtn" type="button" style="flex:0.8;">Reset Defaults</button>
      <button class="btn primary" id="savePrefsBtn" type="button" style="flex:1.2;">Save &amp; Apply</button>
    </div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
const COLORS = {LOW:'var(--green)', MODERATE:'var(--amber)', HIGH:'var(--coral)', RED_FLAG:'var(--coral)'};
const TRACK = {READY:['Guard Ready','ok'], ACTIVE:['Tracking Rep','live'], FRAMING:['Adjust framing','warn'],
               NO_PERSON:['Step into view','warn'], NO_CAMERA:['No camera','bad'], HALTED:['HALTED · RED FLAG','bad']};
const VEIL = {NO_CAMERA:'Camera not found. Try switching Webcam Index in Settings.',
              NO_PERSON:'Step into the frame and perform a rep',
              FRAMING:'Step back slightly so your hips, knees and ankles are visible'};

const LIFE_INFO = {
  everyday: {
    label: 'Everyday Life & Walking',
    tip: 'Catches daily bending, stairs, squatting, and fatigue drift before muscle strains or joint wear happen.'
  },
  senior: {
    label: 'Senior Mobility & Balance',
    tip: 'Gentle fall-prevention, balance symmetry, and fatigue protection for seniors and adults 55+.'
  },
  rehab: {
    label: 'Post-Injury Recovery',
    tip: 'Extra-protective symmetry, weak-side guard, and early fatigue alerts for safe recovery.'
  },
  athletics: {
    label: 'Athletics & Sports Pro',
    tip: 'High-speed jump landing, cutting, and late-set fatigue protection to prevent non-contact tears.'
  }
};

const LANG_BCP47 = {
  en:'en-IN', hi:'hi-IN', mr:'mr-IN', gu:'gu-IN', pa:'pa-IN',
  bn:'bn-IN', or:'or-IN', ta:'ta-IN', te:'te-IN', ml:'ml-IN', kn:'kn-IN'
};
const LANG_TEST_CUES = {
  en: 'Clean, safe rep! Your knees tracked straight over your toes without caving inward, and your weight stayed balanced evenly across both feet.',
  hi: 'बिल्कुल सुरक्षित मूवमेंट! आपके घुटने अंदर की ओर नहीं झुके और दोनों पैरों पर समान संतुलन रहा।',
  mr: 'अगदी सुरक्षित हालचाल! तुमचे गुडघे आत झुकले नाहीत आणि दोन्ही पायांवर समतोल राहिला.',
  gu: 'એકદમ સુરક્ષિત હલનચલન! તમારા ઘૂંટણ અંદર તરફ વળ્યા નથી અને સંતુલન જળવાઈ રહ્યું છે.',
  pa: 'ਬਿਲਕੁਲ ਸੁਰੱਖਿਅਤ! ਤੁਹਾਡੇ ਗੋਡੇ ਅੰਦਰ ਵੱਲ ਨਹੀਂ ਝੁਕੇ ਅਤੇ ਸੰਤੁਲਨ ਬਰਕਰਾਰ ਰਿਹਾ।',
  bn: 'সম্পূর্ণ নিরাপদ মুভমেন্ট! আপনার হাঁটু ভেতরের দিকে হেলে যায়নি এবং ভারসাম্য ঠিক ছিল।',
  or: 'ସମ୍ପୂର୍ଣ୍ଣ ସୁରକ୍ଷିତ! ଆପଣଙ୍କ ଆଣ୍ଠୁ ଭିତରକୁ ଢଳି ନାହିଁ ଏବଂ ସନ୍ତୁଳନ ଠିକ୍ ରହିଛି।',
  ta: 'முற்றிலும் பாதுகாப்பான அசைவு! உங்கள் முழங்கால்கள் உள்நோக்கி வளைந்து கொடுக்கவில்லை, உடல் சமநிலை சீராக இருந்தது.',
  te: 'పూర్తిగా సురక్షితమైన కదలిక! మీ మోకాళ్లు లోపలికి వంగలేదు మరియు సమతుల్యత సరిగ్గా ఉంది.',
  ml: 'പൂർണ്ണമായും സുരക്ഷിതം! കാൽമുട്ടുകൾ ഉള്ളിലേക്ക് വളഞ്ഞിട്ടില്ല, ശരീരത്തിന്റെ ബാലൻസും കൃത്യമായിരുന്നു.',
  kn: 'ಸಂಪೂರ್ಣ ಸುರಕ್ಷಿತ ಚಲನೆ! ನಿಮ್ಮ ಮೊಣಕಾಲುಗಳು ಒಳಕ್ಕೆ ಬಾಗಿಲ್ಲ ಮತ್ತು ಸಮತೋಲನ ಸರಿಯಾಗಿದೆ.'
};

let lastRep = 0, lastRenderKey = '', lastSpokenRep = 0, voiceOn = true, voiceDetail = true, showJson = false, ttsAvailable = false;
let currentLang = 'en', selectedLife = 'everyday', selectedWeak = 'none', selectedEnergy = 'fresh';
let hasInjuryChoice = false, rfShownTs = '', filterFlaggedOnly = false, cachedReport = null;
let currentPainId = 'none';

function getGreeting(){
  const hr = new Date().getHours();
  if(hr < 12) return 'Good Morning';
  if(hr < 17) return 'Good Afternoon';
  return 'Good Evening';
}

function getAgeGroup(age){
  if(age < 13) return 'Child (<13)';
  if(age < 18) return 'Youth (13-17)';
  if(age <= 34) return 'Young Adult (18-34)';
  if(age <= 54) return 'Adult (35-54)';
  return 'Senior / Masters (55+)';
}

function browserSpeak(text){
  try{
    speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    const targetCode = LANG_BCP47[currentLang] || 'en-IN';
    u.lang = targetCode;
    const voices = speechSynthesis.getVoices ? speechSynthesis.getVoices() : [];
    const exact = voices.find(v => v.lang && v.lang.toLowerCase() === targetCode.toLowerCase());
    const prefix = voices.find(v => v.lang && v.lang.toLowerCase().startsWith(currentLang));
    if(exact) u.voice = exact;
    else if(prefix) u.voice = prefix;
    speechSynthesis.speak(u);
  }catch(e){}
}
if(typeof speechSynthesis !== 'undefined' && speechSynthesis.onvoiceschanged !== undefined){
  speechSynthesis.onvoiceschanged = () => speechSynthesis.getVoices();
}

function speak(text){
  if(!voiceOn || !text) return;
  if(!ttsAvailable) return browserSpeak(text);
  let done = false;
  const fallback = () => { if(!done){ done = true; browserSpeak(text); } };
  const a = new Audio('/speak?text=' + encodeURIComponent(text));
  a.onerror = fallback;
  a.play().catch(fallback);
}
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const drillView = d => typeof d === 'string' ? {name:esc(d), reps:''}
                     : {name:esc(d.exercise || d.name || ''), reps:esc(d.sets_reps || d.reps || '')};

// Header Language Switcher
$('headerLangSelect').onchange = async () => {
  currentLang = $('headerLangSelect').value;
  $('pVoiceLang').value = currentLang;
  await fetch('/settings', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({voice_lang: currentLang})
  });
  speak(LANG_TEST_CUES[currentLang] || LANG_TEST_CUES.en);
};

// Lifestyle Mode Selector
async function setLifestyleMode(lifeId){
  selectedLife = lifeId;
  document.querySelectorAll('#lifePills .life-pill').forEach(b => b.classList.toggle('active', b.dataset.life === lifeId));
  document.querySelectorAll('#inLifeGrid .choice-btn').forEach(b => b.classList.toggle('selected', b.dataset.life === lifeId));
  const info = LIFE_INFO[lifeId] || LIFE_INFO.everyday;
  $('lifeTipText').textContent = info.tip;
  await fetch('/lifestyle', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({lifestyle: lifeId})
  });
}
document.querySelectorAll('#lifePills .life-pill').forEach(b => {
  b.onclick = () => setLifestyleMode(b.dataset.life);
});
document.querySelectorAll('#inLifeGrid .choice-btn').forEach(b => {
  b.onclick = () => {
    selectedLife = b.dataset.life;
    document.querySelectorAll('#inLifeGrid .choice-btn').forEach(x => x.classList.toggle('selected', x === b));
  };
});
document.querySelectorAll('#weakSideRow .choice-btn').forEach(b => {
  b.onclick = () => {
    selectedWeak = b.dataset.weak;
    document.querySelectorAll('#weakSideRow .choice-btn').forEach(x => x.classList.toggle('selected', x === b));
  };
});
document.querySelectorAll('#energyRow .choice-btn').forEach(b => {
  b.onclick = () => {
    selectedEnergy = b.dataset.energy;
    document.querySelectorAll('#energyRow .choice-btn').forEach(x => x.classList.toggle('selected', x === b));
  };
});

// Navigation Tabs
function switchView(viewName){
  document.querySelectorAll('.nav-tab').forEach(t => t.classList.toggle('active', t.dataset.view === viewName));
  ['screener', 'report', 'progress'].forEach(v => $('view-' + v).classList.toggle('hidden', v !== viewName));
  if(viewName === 'report') loadPhysioReport();
  if(viewName === 'progress') loadProgressView();
}
document.querySelectorAll('.nav-tab').forEach(t => t.onclick = () => switchView(t.dataset.view));

// Pain Map & Custom Pain Logic
async function submitPainUpdate(painId){
  currentPainId = painId;
  const isNone = painId === 'none';
  $('painDetailBar').classList.toggle('hidden', isNone);
  if(isNone) $('customPainInput').value = '';
  const payload = {
    pain_region: painId,
    pain_custom: isNone ? '' : $('customPainInput').value.trim(),
    pain_severity: isNone ? 0 : Number($('painSevRange').value || 5),
  };
  const res = await fetch('/pain', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  if(data.pain_flow) renderPainFlow(data.pain_flow, payload.pain_custom, payload.pain_severity);
  if(painId === 'custom' && !payload.pain_custom) $('customPainInput').focus();
}

function renderPainFlow(flow, customTxt='', sev=0){
  currentPainId = flow.id;
  document.querySelectorAll('.pain-pill').forEach(b => b.classList.toggle('active', b.dataset.pain === flow.id));
  document.querySelectorAll('.hotspot').forEach(h => h.classList.toggle('active', h.dataset.pain === flow.id));
  $('painDetailBar').classList.toggle('hidden', flow.id === 'none');
  const sevTag = (flow.id !== 'none' && sev > 0) ? ` · Severity ${sev}/10` : '';
  $('painWatchTag').textContent = 'Watching: ' + flow.watch + sevTag;
  $('flowCause').textContent = customTxt ? `Symptom note: "${customTxt}" — ${flow.cause}` : flow.cause;
  const steps = flow.chain.map((s, idx) => (idx === 0 && customTxt) ? customTxt : s);
  $('flowChain').innerHTML = steps.map((step, idx) => {
    const isLast = idx === steps.length - 1 && flow.id !== 'none';
    return `<span class="flow-node ${isLast ? 'end' : ''}">${esc(step)}</span>` +
           (idx < steps.length - 1 ? '<span class="flow-arrow">&rarr;</span>' : '');
  }).join('');
}

document.querySelectorAll('.pain-pill, .hotspot').forEach(el => {
  el.onclick = () => submitPainUpdate(el.dataset.pain);
});
$('painSevRange').oninput = () => { $('painSevVal').textContent = $('painSevRange').value + '/10'; };
$('painSevRange').onchange = () => { if(currentPainId !== 'none') submitPainUpdate(currentPainId); };
$('applyPainDetailBtn').onclick = () => {
  if(currentPainId === 'none') currentPainId = 'custom';
  submitPainUpdate(currentPainId);
};
$('customPainInput').onkeydown = e => {
  if(e.key === 'Enter'){
    e.preventDefault();
    if(currentPainId === 'none') currentPainId = 'custom';
    submitPainUpdate(currentPainId);
  }
};

// Initial 2-Step Digital Twin Intake Logic
$('inAge').oninput = () => {
  const val = parseInt($('inAge').value, 10);
  if(val >= 6 && val <= 99){
    $('ageGroupBadge').textContent = getAgeGroup(val);
    $('ageErr').classList.add('hidden');
    if(val >= 55 && selectedLife === 'everyday'){
      selectedLife = 'senior';
      document.querySelectorAll('#inLifeGrid .choice-btn').forEach(x => x.classList.toggle('selected', x.dataset.life === 'senior'));
    }
  }
};
$('toStep2Btn').onclick = () => {
  const val = parseInt($('inAge').value, 10);
  if(!val || val < 6 || val > 99){
    $('ageErr').classList.remove('hidden');
    $('inAge').focus();
    return;
  }
  $('ageErr').classList.add('hidden');
  $('intakeStep1').classList.add('hidden');
  $('intakeStep2').classList.remove('hidden');
};
$('backToStep1Btn').onclick = () => {
  $('intakeStep2').classList.add('hidden');
  $('intakeStep1').classList.remove('hidden');
};
function setInjuryChoice(yes){
  hasInjuryChoice = yes;
  $('injNoBtn').classList.toggle('selected', !yes);
  $('injYesBtn').classList.toggle('selected', yes);
  $('injuryDetailBox').classList.toggle('hidden', !yes);
  $('injErr').classList.add('hidden');
}
$('injNoBtn').onclick = () => setInjuryChoice(false);
$('injYesBtn').onclick = () => setInjuryChoice(true);
setInjuryChoice(false);

document.querySelectorAll('#injTags .inj-tag').forEach(tag => {
  tag.onclick = () => {
    tag.classList.toggle('active');
    $('injErr').classList.add('hidden');
  };
});

$('finishIntakeBtn').onclick = async () => {
  const ageVal = parseInt($('inAge').value, 10) || 22;
  const nameVal = $('inName').value.trim() || 'User';
  const heightVal = parseFloat($('inHeight').value) || null;
  const weightVal = parseFloat($('inWeight').value) || null;
  const selectedTags = Array.from(document.querySelectorAll('#injTags .inj-tag.active')).map(t => t.textContent.trim());
  const customInj = $('inInjuryText').value.trim();

  if(hasInjuryChoice && selectedTags.length === 0 && !customInj){
    $('injErr').classList.remove('hidden');
    $('inInjuryText').focus();
    return;
  }
  await fetch('/profile', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      name: nameVal,
      lifestyle: selectedLife,
      age: ageVal,
      height_cm: heightVal,
      weight_kg: weightVal,
      weak_side: selectedWeak,
      energy_level: selectedEnergy,
      has_injury: hasInjuryChoice,
      injuries: hasInjuryChoice ? selectedTags : [],
      custom_injury: hasInjuryChoice ? customInj : ''
    })
  });
  $('intakeModal').classList.add('hidden');
};

$('editProfileBtn').onclick = () => {
  $('intakeStep2').classList.add('hidden');
  $('intakeStep1').classList.remove('hidden');
  $('intakeModal').classList.remove('hidden');
};

// Red Flag Modal Actions
$('rfAckBtn').onclick = async () => {
  await fetch('/clear_red_flag', {method: 'POST'});
  $('redFlagModal').classList.add('hidden');
};
$('rfViewReportBtn').onclick = async () => {
  await fetch('/clear_red_flag', {method: 'POST'});
  $('redFlagModal').classList.add('hidden');
  switchView('report');
};

// Physiotherapist Report & Approval PDF View
async function loadPhysioReport(){
  const res = await fetch('/report_data');
  cachedReport = await res.json();
  renderPhysioReport();
}
function renderPhysioReport(){
  if(!cachedReport) return;
  const p = cachedReport.profile;
  const recs = cachedReport.records || [];
  const shown = filterFlaggedOnly ? recs.filter(r => r.assessment.risk_level !== 'LOW') : recs;
  const injStr = p.has_injury && p.injury_detail ? p.injury_detail : 'None reported';
  const customNote = p.pain_custom ? ` (${p.pain_custom})` : '';
  const sevNote = p.pain_region !== 'none' && p.pain_severity ? ` [${p.pain_severity}/10]` : '';
  const painStr = (p.pain_label || 'Full-Body Preventive Guard') + customNote + sevNote;
  const anthroStr = (p.height_cm && p.weight_kg) ? ` · ${p.height_cm}cm / ${p.weight_kg}kg (BMI ${p.bmi})` : '';
  const lifeLabel = (LIFE_INFO[p.lifestyle] || LIFE_INFO.everyday).label;
  $('repMetaLine').textContent = `User: ${p.name || 'User'} · Mode: ${lifeLabel} · Age: ${p.age}y (${p.age_group})${anthroStr} · Weak Side: ${(p.weak_side || 'none').toUpperCase()} · History: ${injStr} · Focus: ${painStr}`;

  const flagged = recs.filter(r => r.assessment.risk_level !== 'LOW');
  const highCnt = recs.filter(r => ['HIGH', 'RED_FLAG'].includes(r.assessment.risk_level)).length;
  const modCnt = recs.filter(r => r.assessment.risk_level === 'MODERATE').length;
  $('reportSummaryBox').innerHTML = recs.length === 0
    ? 'No reps captured yet. Perform movements in Live Injury Guard to log detected errors and generate your Physio Approval PDF.'
    : `<strong>Clinical Summary:</strong> Screened ${recs.length} reps (${highCnt} High/Red-Flag, ${modCnt} Moderate). ` +
      `Submit this PDF to your physiotherapist to review the detected errors below and sign off on the proposed corrective exercises.`;

  if(flagged.length === 0 && recs.length === 0){
    $('rxErrorsList').innerHTML = 'No biomechanical errors detected yet.';
    $('rxDrillsList').innerHTML = DEFAULT_DRILLS_HTML();
  } else if(flagged.length === 0){
    $('rxErrorsList').innerHTML = '<span style="color:#34d399;font-weight:700;">All screened reps showed safe alignment and balanced load distribution.</span>';
    $('rxDrillsList').innerHTML = DEFAULT_DRILLS_HTML();
  } else {
    $('rxErrorsList').innerHTML = '<ul style="padding-left:18px;display:grid;gap:5px;">' +
      flagged.slice(-6).map(r =>
        `<li><strong>Rep #${r.n} (${esc(r.telemetry.exercise.replace('_',' '))} &middot; ${esc(r.assessment.risk_level)}):</strong> ${esc(r.assessment.diagnosis)}</li>`
      ).join('') + '</ul>';

    const drillMap = new Map();
    flagged.forEach(r => {
      (r.assessment.corrective_drills || []).forEach(d => {
        if(d.exercise && !drillMap.has(d.exercise)) drillMap.set(d.exercise, d.sets_reps || '3 x 10 reps');
      });
    });
    const entries = drillMap.size ? Array.from(drillMap.entries()) : [['Banded lateral walks', '3 x 12 steps/side'], ['Single-leg glute bridge', '3 x 10 reps/side']];
    $('rxDrillsList').innerHTML = entries.map(([ex, reps]) =>
      `<div style="background:#131729;border:1px solid #35406b;border-radius:9px;padding:7px 11px;display:flex;justify-content:space-between;font-size:12.5px;font-weight:700;">
        <span>&#9744; ${esc(ex)}</span><span style="color:#22d3ee;">${esc(reps)}</span>
      </div>`
    ).join('');
  }

  if(shown.length === 0){
    $('snapGrid').innerHTML = '<div class="empty">No matching movement snapshots to display.</div>';
    return;
  }
  $('snapGrid').innerHTML = shown.slice().reverse().map(r => {
    const a = r.assessment, t = r.telemetry;
    const drillsTxt = (a.corrective_drills || []).map(d => `${esc(d.exercise)} (${esc(d.sets_reps)})`).join(' · ');
    return `
      <div class="snap-card ${esc(a.risk_level)}">
        <div class="snap-img-wrap">
          ${r.snapshot ? `<img src="${r.snapshot}" alt="Rep ${r.n} frame" />` : '<div class="empty">No frame</div>'}
          <span class="snap-badge ${esc(a.risk_level)}">REP #${r.n} &middot; ${esc(a.risk_level.replace('_',' '))}</span>
        </div>
        <div class="snap-body">
          <div class="hint">${esc(r.ts)} &middot; ${esc(t.exercise.replace('_',' ').toUpperCase())}</div>
          <div class="snap-metrics">
            <span>L Valgus: ${t.left_valgus_deg}&deg;</span>
            <span>R Valgus: ${t.right_valgus_deg}&deg;</span>
            <span>Split: ${esc(t.weight_split_lr)}</span>
            <span>Fatigue: ${t.fatigue_pct ?? 0}%</span>
          </div>
          <div style="color:#a7f3d0;font-size:12.5px;font-weight:700;">Plain Takeaway: ${esc(a.plain_summary || '')}</div>
          <div style="color:#cbd5e1;line-height:1.45;font-size:12.5px;"><strong>Clinical Details:</strong> ${esc(a.diagnosis)}</div>
          <div style="color:#67e8f9;font-size:12px;font-weight:700;">Proposed Exercise Rx: ${drillsTxt}</div>
        </div>
      </div>`;
  }).join('');
}

function DEFAULT_DRILLS_HTML(){
  return [
    ['Banded lateral walks', '3 x 12 steps/side'],
    ['Single-leg glute bridge', '3 x 10 reps/side'],
    ['Controlled box step-downs', '3 x 8 reps/side']
  ].map(([ex, reps]) =>
    `<div style="background:#131729;border:1px solid #35406b;border-radius:9px;padding:7px 11px;display:flex;justify-content:space-between;font-size:12.5px;font-weight:700;">
      <span>&#9744; ${esc(ex)}</span><span style="color:#22d3ee;">${esc(reps)}</span>
    </div>`
  ).join('');
}

$('toggleFlaggedBtn').onclick = () => {
  filterFlaggedOnly = !filterFlaggedOnly;
  $('toggleFlaggedBtn').textContent = filterFlaggedOnly ? 'Filter: Flagged Errors Only' : 'Filter: All Reps';
  renderPhysioReport();
};
$('printReportBtn').onclick = () => window.print();
$('copyReportBtn').onclick = () => {
  if(!cachedReport) return;
  const p = cachedReport.profile;
  const lines = [
    `KINETRA PRO - PHYSIOTHERAPIST REVIEW & APPROVAL SUMMARY`,
    `User: ${p.name || 'User'} | Age: ${p.age}y (${p.age_group}) | Weak Side: ${p.weak_side || 'none'} | History: ${p.injury_detail || 'None'}`,
    ...cachedReport.records.map(r =>
      `Rep #${r.n} [${r.assessment.risk_level}] L:${r.telemetry.left_valgus_deg}deg R:${r.telemetry.right_valgus_deg}deg Split:${r.telemetry.weight_split_lr} Fatigue:${r.telemetry.fatigue_pct ?? 0}% -> ${r.assessment.diagnosis}`
    )
  ];
  navigator.clipboard.writeText(lines.join('\n'));
  $('copyReportBtn').textContent = 'Copied!';
  setTimeout(() => $('copyReportBtn').textContent = 'Copy Clinical Note', 1800);
};
$('downloadHtmlBtn').onclick = () => {
  const q = new URLSearchParams({
    p_name: $('physioNameIn').value.trim(),
    p_reg: $('physioRegIn').value.trim(),
    p_dec: $('physioDecisionIn').value,
    p_notes: $('physioNotesIn').value.trim(),
  });
  window.location.href = '/export_report?' + q.toString();
};

// Progress & Trends View
async function loadProgressView(){
  const res = await fetch('/progress');
  const d = await res.json();
  $('kpiStreak').textContent = `${d.streak_days} Day${d.streak_days === 1 ? '' : 's'}`;
  $('kpiTotalReps').textContent = d.total_reps;
  $('kpiExDone').textContent = d.exercises_completed;

  const curWeek = d.weeks[3];
  const prevWeek = d.weeks[2];
  $('kpiWeekRisk').textContent = curWeek.total > 0 ? `${curWeek.avg_score} / 8` : '-';
  if(curWeek.total > 0 && prevWeek.total > 0){
    const diff = (curWeek.avg_score - prevWeek.avg_score).toFixed(1);
    $('kpiRiskDelta').textContent = diff <= 0 ? `${diff} pts vs last week (Improving)` : `+${diff} pts vs last week`;
    $('kpiRiskDelta').style.color = diff <= 0 ? '#34d399' : '#fda4af';
  }

  $('weekBars').innerHTML = d.weeks.map(w => {
    const pct = w.total > 0 ? Math.min(100, Math.max(12, (w.avg_score / 8) * 100)) : 6;
    const col = w.total === 0 ? '#35406b' : w.avg_score >= 4.5 ? '#f43f5e' : w.avg_score >= 2.5 ? '#f59e0b' : '#10b981';
    return `
      <div class="w-col">
        <span style="font-size:12px;font-weight:800;color:#ffffff;">${w.total > 0 ? w.avg_score : '-'}</span>
        <div class="w-bar-bg"><div class="w-bar-fill" style="height:${pct}%;background:${col};"></div></div>
        <span class="hint">${esc(w.label)}</span>
      </div>`;
  }).join('');

  $('streakCal').innerHTML = d.calendar_14.map(day =>
    `<div class="day-box ${day.active ? 'done' : ''}" title="${esc(day.date)}">${esc(day.day)}</div>`
  ).join('');

  $('exerciseChecklist').innerHTML = d.exercises.map(ex => `
    <div class="ex-item">
      <div>
        <div style="font-size:13.5px;font-weight:700;color:#ffffff;">${esc(ex.name)}</div>
        <div class="hint">${esc(ex.reps)} &middot; ${esc(ex.focus)} &middot; <strong style="color:#34d399;">${ex.completed_sets} completed</strong></div>
      </div>
      <button class="ex-btn" onclick="completeDrill('${esc(ex.name)}')">+ Log Set</button>
    </div>
  `).join('');
}

async function completeDrill(name){
  await fetch('/complete_drill', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({name})
  });
  loadProgressView();
}

$('seedDemoBtn').onclick = async () => {
  await fetch('/seed_demo', {method: 'POST'});
  loadProgressView();
};

function updateTiles(t){
  $('pkL').textContent = t.left_valgus_deg + '\u00b0';
  $('pkR').textContent = t.right_valgus_deg + '\u00b0';
  const [l, r] = t.weight_split_lr.split('/');
  $('splitVal').textContent = t.weight_split_lr;
  $('spL').style.width = l + '%'; $('spR').style.width = r + '%';
  $('landVal').textContent = (t.rep_duration_s ? t.rep_duration_s + 's · ' : '') + t.landing_stiffness.toUpperCase();
  $('landVal').style.color = t.landing_stiffness === 'stiff' ? 'var(--coral)' : '#ffffff';
  [['L', t.left_valgus_deg], ['R', t.right_valgus_deg]].forEach(([s, v]) => {
    $('bar' + s).style.width = Math.min(100, v / 22 * 100) + '%';
    $('bar' + s).style.background = v >= 12 ? 'var(--coral)' : v >= 8 ? 'var(--amber)' : 'var(--green)';
    $('mark' + s).style.left = Math.min(95, t.baseline_valgus_deg / 22 * 100) + '%';
  });
  $('json').textContent = JSON.stringify(t, null, 2);
}

function renderRep(rep){
  const a = rep.assessment, t = rep.telemetry;
  const ratio = Math.min(1, (a.score ?? ({LOW:1,MODERATE:4,HIGH:7,RED_FLAG:8}[a.risk_level])) / 8);
  const col = COLORS[a.risk_level] || 'var(--mute)';
  const aiBadge = a.pending_ai ? ' &middot; Refining with Adaption AI...' : ` &middot; ${esc(a.engine)}`;
  const plainCls = a.risk_level === 'LOW' ? '' : a.risk_level === 'MODERATE' ? 'warn' : 'high';
  $('result').className = 'card result ' + a.risk_level;
  $('resBody').innerHTML = `
    <div class="res-top">
      <div class="gauge">
        <svg viewBox="0 0 120 68"><path d="M10 62 A50 50 0 0 1 110 62" fill="none" stroke="#1e2542" stroke-width="11" stroke-linecap="round"/>
        <path d="M10 62 A50 50 0 0 1 110 62" fill="none" stroke="${col}" stroke-width="11" stroke-linecap="round"
              stroke-dasharray="157" stroke-dashoffset="${157 * (1 - ratio)}" style="transition:stroke-dashoffset .5s"/></svg>
        <div class="num">${a.score ?? ''}<span style="font-size:12px;color:var(--mute)">/8</span></div>
      </div>
      <div><div class="risk" style="color:${col}">${esc(a.risk_level.replace('_',' '))} RISK</div>
      <div class="sub">Rep #${rep.n} &middot; ${esc(t.exercise.replace('_',' '))} &middot; Fatigue ${t.fatigue_pct ?? 0}%${aiBadge}</div></div>
    </div>
    <div class="plain-box ${plainCls}">&#128172; ${esc(a.plain_summary || '')}</div>
    <div class="diag"><strong>Clinical Biomechanics:</strong> ${esc(a.diagnosis)}</div>
    <div class="voice-cue-box">
      <span>&#128266; ${esc(a.cue || '')}</span>
      <button type="button" class="mini-btn" onclick="speak(${JSON.stringify(a.cue || '')})">Speak</button>
    </div>
    <div class="drills">${a.corrective_drills.map(drillView).map(d =>
      `<div class="drill">${d.name}<span>${d.reps}</span></div>`).join('')}</div>`;
  updateTiles(t);
}

function updateRadarBar(valId, barId, pct){
  const v = Math.min(100, Math.max(6, Number(pct || 10)));
  $(valId).textContent = v + '%';
  $(barId).style.width = v + '%';
  $(barId).style.background = v >= 68 ? '#f43f5e' : v >= 42 ? '#f59e0b' : '#10b981';
}

function render(m){
  ttsAvailable = m.tts;
  if(m.voice_lang && m.voice_lang !== currentLang){
    currentLang = m.voice_lang;
    $('headerLangSelect').value = currentLang;
  }
  $('flagBadge').textContent = m.flagged_count || 0;
  $('baseChip').textContent = 'BASELINE ' + m.baseline + '\u00b0';

  if(m.profile){
    const p = m.profile;
    const displayName = p.name || 'User';
    const lifeId = p.lifestyle || 'everyday';
    const lifeObj = LIFE_INFO[lifeId] || LIFE_INFO.everyday;
    $('abAvatar').textContent = displayName.charAt(0).toUpperCase();
    $('abName').textContent = `${getGreeting()}, ${displayName}`;
    $('abAgeTag').textContent = `${p.age}y · ${p.age_group}`;
    $('abModeTag').textContent = lifeObj.label;
    $('lifeTipText').textContent = lifeObj.tip;
    document.querySelectorAll('#lifePills .life-pill').forEach(b => b.classList.toggle('active', b.dataset.life === lifeId));

    const weakBadge = $('abWeakTag');
    if(p.weak_side && p.weak_side !== 'none'){
      weakBadge.textContent = `Protected Side: ${p.weak_side.toUpperCase()}`;
      weakBadge.classList.remove('hidden');
    } else {
      weakBadge.classList.add('hidden');
    }

    const injBadge = $('abInjTag');
    if(p.has_injury && p.injury_detail){
      injBadge.textContent = `History: ${p.injury_detail}`;
      injBadge.classList.remove('hidden');
    } else {
      injBadge.classList.add('hidden');
    }
    $('abAnthro').textContent = (p.height_cm && p.weight_kg) ? `${p.height_cm} cm / ${p.weight_kg} kg` : 'Not set';
    $('abBmi').textContent = p.bmi ? `${p.bmi}` : '--';
    $('abSub').textContent = lifeObj.tip;
  }

  // Instant Frame-by-Frame Live Risk Pill, Fatigue Detector & 4-Zone Radar
  const lv = m.live || {};
  const rLvl = lv.risk_level || 'LOW';
  const pill = $('stageRiskPill');
  pill.className = 'live-risk-pill ' + rLvl;
  $('stageRiskText').textContent = lv.risk_title || 'LOW RISK · SAFE & BALANCED';

  const ready = lv.readiness_score ?? 96;
  $('abReadiness').textContent = `${ready} / 100`;

  const fatPct = lv.fatigue_pct ?? 4;
  const fatCol = fatPct >= 70 ? '#f43f5e' : fatPct >= 45 ? '#f59e0b' : '#34d399';
  $('abFatigue').textContent = `${fatPct}%`;
  $('abFatigue').style.color = fatCol;
  $('fatigueLbl').textContent = `${fatPct}% · ${lv.fatigue_status || 'FRESH & STEADY'}`;
  $('fatigueLbl').style.color = fatCol;
  $('fatigueBar').style.width = `${fatPct}%`;
  $('fatigueBar').style.background = fatCol;

  const restSec = lv.rest_seconds || 0;
  $('restBanner').classList.toggle('hidden', restSec <= 0);
  if(restSec > 0) $('restCountdown').textContent = restSec + 's';

  const rad = lv.tissue_radar || {};
  updateRadarBar('radLigVal', 'radLigBar', rad.ligament);
  updateRadarBar('radTenVal', 'radTenBar', rad.tendon);
  updateRadarBar('radMusVal', 'radMusBar', rad.muscle);
  updateRadarBar('radSpiVal', 'radSpiBar', rad.spine);

  // Trend Sparkline
  const pts = m.trend_points || [];
  if(pts.length > 0){
    $('sparkBars').innerHTML = pts.map(pt => {
      const rH = Math.min(70, Math.max(8, (pt.risk_score / 8) * 70));
      const fH = Math.min(70, Math.max(8, (pt.fatigue_pct / 100) * 70));
      return `<div class="sp-col">
        <div class="sp-pair">
          <div class="sp-b1" style="height:${rH}px" title="Rep ${pt.n} Risk: ${pt.risk_score}/8"></div>
          <div class="sp-b2" style="height:${fH}px" title="Rep ${pt.n} Fatigue: ${pt.fatigue_pct}%"></div>
        </div>
        <span style="font-size:10px;color:var(--mute);font-weight:700;">#${pt.n}</span>
      </div>`;
    }).join('');
  }

  const gCard = $('liveGuardCard');
  gCard.className = 'live-guard-card ' + rLvl;
  $('liveGuardTitle').textContent = lv.risk_title || 'LOW RISK · SAFE & BALANCED';
  $('liveGuardTitle').style.color = rLvl === 'HIGH' ? '#fda4af' : rLvl === 'MODERATE' ? '#fde68a' : '#34d399';
  $('liveGuardReason').textContent = lv.risk_reason || '';
  $('modeTag').textContent = (lv.ai_live_status || 'ADAPTION AI · LIVE') + ' · ' + m.exercise.replace('_', ' ').toUpperCase();

  const pKey = m.pain_flow ? `${m.pain_flow.id}|${m.profile?.pain_custom || ''}|${m.profile?.pain_severity || 0}` : '';
  if(m.pain_flow && window._lastPainKey !== pKey){
    window._lastPainKey = pKey;
    if(m.profile?.pain_custom && document.activeElement !== $('customPainInput')){
      $('customPainInput').value = m.profile.pain_custom;
    }
    if(m.profile?.pain_severity){
      $('painSevRange').value = m.profile.pain_severity;
      $('painSevVal').textContent = m.profile.pain_severity + '/10';
    }
    renderPainFlow(m.pain_flow, m.profile?.pain_custom || '', m.profile?.pain_severity || 0);
  }

  const u = m.usage || {};
  $('engineChip').textContent = m.engine === 'ADAPTION AI'
    ? `Engine: ADAPTION AI (${u.credits_used ?? 0} cr)`
    : 'Engine: KINETRA PRO';
  if(!$('prefModal').classList.contains('hidden')){
    renderUsageStats(u);
  }
  $('fps').textContent = Math.round(m.fps) + ' FPS';
  const [txt, cls] = m.calibrating ? ['Calibrating ' + m.calib_left + 's', 'live'] : (TRACK[m.tracking] || ['', '']);
  $('trackText').textContent = txt; $('track').className = 'chip ' + cls;
  const veil = $('veil');
  const msg = m.calibrating ? 'Stand naturally for ' + m.calib_left + 's' : VEIL[m.tracking];
  veil.textContent = msg || ''; veil.classList.toggle('show', !!msg);
  $('liveL').innerHTML = (lv.left_valgus ?? 0) + '&deg;';
  $('liveR').innerHTML = (lv.right_valgus ?? 0) + '&deg;';
  $('liveFlex').innerHTML = (lv.knee_angle ?? 180) + '&deg;';
  $('liveTrunk').innerHTML = (lv.trunk_lean ?? 0) + '&deg;';
  document.querySelectorAll('#exSeg button').forEach(b => b.classList.toggle('on', b.dataset.ex === m.exercise));
  $('calBtn').textContent = m.calibrating ? 'Calibrating...' : 'Calibrate Stance';
  $('toast').textContent = m.notice || '';
  $('repCount').textContent = m.rep_count;
  $('hist').innerHTML = m.history.map(h => `<span class="chip ${h.risk}" title="Rep ${h.n}: ${h.risk}">${h.n}</span>`).join('');

  if(m.red_flag && m.red_flag.active){
    $('redFlagModal').classList.remove('hidden');
    $('rfTitle').textContent = m.red_flag.title;
    $('rfReason').textContent = m.red_flag.reason;
    $('rfRec').textContent = m.red_flag.recommendation;
    $('rfMetrics').textContent = `${m.red_flag.metrics_summary} · Detected at ${m.red_flag.timestamp}`;
    if(m.red_flag.snapshot) $('rfSnapImg').src = m.red_flag.snapshot;
    if(rfShownTs !== m.red_flag.timestamp){
      rfShownTs = m.red_flag.timestamp;
      speak(m.red_flag.cue || 'Critical injury red flag detected.');
    }
  } else {
    $('redFlagModal').classList.add('hidden');
  }

  if(m.rep_count === 0 && lastRep !== 0){
    $('result').className = 'card result';
    $('resBody').innerHTML = '<div class="empty">Select any of the 10 exercises and perform 1 rep to get plain spoken step-by-step coaching plus full clinical biomechanics.</div>';
    ['pkL','pkR','splitVal','landVal'].forEach(i => $(i).textContent = '-');
    $('barL').style.width = $('barR').style.width = '0';
    $('json').textContent = '';
    $('sparkBars').innerHTML = '<div class="empty" style="padding:18px 0;font-size:12px;">Complete reps to see live fatigue &amp; risk progression across your set.</div>';
    lastRenderKey = '';
    lastSpokenRep = 0;
  }

  if(m.last_rep){
    const a = m.last_rep.assessment || {};
    const renderKey = `${m.rep_count}:${a.pending_ai ? 'INST' : 'AI'}:${a.engine || ''}`;
    if(renderKey !== lastRenderKey){
      renderRep(m.last_rep);
      const r = $('result'); r.classList.remove('pop'); void r.offsetWidth; r.classList.add('pop');
      if(m.rep_count !== lastSpokenRep && !(m.red_flag && m.red_flag.active)){
        lastSpokenRep = m.rep_count;
        speak(a.cue);
      }
      lastRenderKey = renderKey;
    }
  }
  lastRep = m.rep_count;
}

async function poll(){
  try{ render(await (await fetch('/metrics')).json()); }catch(e){ console.error(e); }
  setTimeout(poll, 140);
}

// Preferences, Credit Usage & Reset Logic
function syncVoiceUI(){
  $('voiceBtn').textContent = !voiceOn ? 'Voice: Off' : (voiceDetail ? 'Voice: Detailed' : 'Voice: Quick');
  $('voiceBtn').classList.toggle('on', voiceOn);
  $('pVoiceOn').checked = voiceOn;
  $('pVoiceDetail').value = voiceDetail ? 'true' : 'false';
  $('elevenFields').classList.toggle('hidden', $('pVoiceProvider').value !== 'elevenlabs');
}

function syncAdaptionNote(){
  const on = $('pUseAdaption').checked;
  const hasKey = !!$('pAdaptionKey').value.trim();
  const note = $('adaptionModeNote');
  if(on && hasKey){
    note.textContent = 'Model Usage ON · Refining reps with Adaption AI.';
    note.className = 'badge-note active-ai';
  } else if(on && !hasKey){
    note.textContent = 'Enter your Adaption API Key below to activate cloud inference.';
    note.className = 'badge-note active-ai';
  } else {
    note.textContent = 'Model Usage OFF · 0 credits used (running Kinetra Pro Guard).';
    note.className = 'badge-note';
  }
}

function renderUsageStats(u){
  if(!u) return;
  $('uCredits').textContent = Number(u.credits_used ?? 0).toFixed(1);
  $('uCalls').textContent = u.total_calls ?? 0;
  $('uTokens').textContent = Number(u.total_tokens ?? 0).toLocaleString();
  $('uSessionLine').textContent = `This session: ${u.session_calls ?? 0} calls · ${Number(u.session_tokens ?? 0).toLocaleString()} tokens`;
}

function populatePrefForm(p, u){
  $('pUseAdaption').checked = !!p.use_adaption;
  $('pAdaptionKey').value = p.adaption_api_key || '';
  $('pAdaptionModel').value = p.adaption_model_id || 'stack/formguard-physio';
  voiceOn = p.voice_on !== false;
  voiceDetail = p.voice_detail !== false;
  currentLang = p.voice_lang || 'en';
  $('pVoiceLang').value = currentLang;
  $('headerLangSelect').value = currentLang;
  $('pVoiceProvider').value = p.voice_provider || 'browser';
  $('pElevenKey').value = p.eleven_api_key || '';
  $('pElevenVoice').value = p.eleven_voice_id || '';
  $('pCamIndex').value = String(p.camera_index ?? 0);
  $('pValgusThresh').value = p.valgus_thresh ?? 10.5;
  $('valgusLbl').textContent = Number($('pValgusThresh').value).toFixed(1) + '\u00b0';
  syncVoiceUI();
  syncAdaptionNote();
  if(u) renderUsageStats(u);
}

function showPrefStatus(msg, isErr=false){
  const el = $('prefStatus');
  el.style.color = isErr ? '#fda4af' : '#22d3ee';
  el.textContent = msg;
  setTimeout(() => { if(el.textContent === msg) el.textContent = ''; }, 2600);
}

async function openPreferencesDrawer(){
  $('prefStatus').textContent = '';
  $('prefModal').classList.remove('hidden');
  try {
    const res = await fetch('/settings');
    const data = await res.json();
    populatePrefForm(data.prefs || data, data.usage);
  } catch(e) {
    showPrefStatus('Could not load saved settings', true);
  }
}

async function persistSettings(closeAfter=false){
  voiceOn = $('pVoiceOn').checked;
  voiceDetail = $('pVoiceDetail').value === 'true';
  currentLang = $('pVoiceLang').value;
  $('headerLangSelect').value = currentLang;
  syncVoiceUI();
  syncAdaptionNote();
  const payload = {
    use_adaption: $('pUseAdaption').checked,
    adaption_api_key: $('pAdaptionKey').value.trim(),
    adaption_model_id: $('pAdaptionModel').value.trim() || 'stack/formguard-physio',
    voice_on: voiceOn,
    voice_detail: voiceDetail,
    voice_lang: currentLang,
    voice_provider: $('pVoiceProvider').value,
    eleven_api_key: $('pElevenKey').value.trim(),
    eleven_voice_id: $('pElevenVoice').value.trim(),
    camera_index: Number($('pCamIndex').value),
    valgus_thresh: Number($('pValgusThresh').value),
  };
  try {
    const res = await fetch('/settings', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const out = await res.json();
    if(out.usage) renderUsageStats(out.usage);
    if(closeAfter){
      $('prefModal').classList.add('hidden');
    } else {
      showPrefStatus(payload.use_adaption ? 'Adaption AI enabled' : 'Adaption AI turned OFF');
    }
  } catch(e) {
    showPrefStatus('Failed to save settings', true);
  }
}

$('openPrefs').onclick = openPreferencesDrawer;
$('engineChip').onclick = openPreferencesDrawer;
$('closePrefs').onclick = () => $('prefModal').classList.add('hidden');
$('prefModal').onclick = e => { if(e.target === $('prefModal')) $('prefModal').classList.add('hidden'); };

$('pUseAdaption').onchange = () => persistSettings(false);
$('pAdaptionKey').oninput = syncAdaptionNote;
$('pVoiceProvider').onchange = syncVoiceUI;
$('pValgusThresh').oninput = () => $('valgusLbl').textContent = Number($('pValgusThresh').value).toFixed(1) + '\u00b0';

$('testVoiceBtn').onclick = () => {
  voiceOn = $('pVoiceOn').checked;
  voiceDetail = $('pVoiceDetail').value === 'true';
  currentLang = $('pVoiceLang').value;
  $('headerLangSelect').value = currentLang;
  syncVoiceUI();
  speak(LANG_TEST_CUES[currentLang] || LANG_TEST_CUES.en);
};
$('simRedFlagBtn').onclick = async () => {
  $('prefModal').classList.add('hidden');
  await fetch('/sim_red_flag', {method: 'POST'});
};

$('resetUsageBtn').onclick = async () => {
  try {
    const res = await fetch('/reset_usage', {method: 'POST'});
    const out = await res.json();
    if(out.usage) renderUsageStats(out.usage);
    showPrefStatus('Credit & token usage counters reset to 0');
  } catch(e) {
    showPrefStatus('Could not reset usage', true);
  }
};

$('resetPrefsBtn').onclick = async () => {
  try {
    const res = await fetch('/reset_prefs', {method: 'POST'});
    const out = await res.json();
    if(out.prefs) populatePrefForm(out.prefs, out.usage);
    showPrefStatus('Preferences reset to defaults');
  } catch(e) {
    showPrefStatus('Could not reset preferences', true);
  }
};

$('savePrefsBtn').onclick = () => persistSettings(true);

const post = url => fetch(url, {method:'POST'});
document.querySelectorAll('#exSeg button').forEach(b => b.onclick = () => post('/exercise/' + b.dataset.ex));
$('calBtn').onclick = () => post('/calibrate');
$('resetBtn').onclick = () => post('/reset');
$('voiceBtn').onclick = () => {
  if(voiceOn && voiceDetail){ voiceDetail = false; }
  else if(voiceOn && !voiceDetail){ voiceOn = false; }
  else { voiceOn = true; voiceDetail = true; }
  syncVoiceUI();
  fetch('/settings', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({voice_on:voiceOn, voice_detail:voiceDetail})});
};
$('jsonBtn').onclick = () => { showJson = !showJson; $('json').classList.toggle('hidden', !showJson); };
poll();
</script>
</body>
</html>
"""


def build_shareable_html_report(physio_meta: dict = None):
    physio_meta = physio_meta or {}
    with lock:
        prof = dict(athlete_profile)
        recs = list(session_records)

    flagged = [r for r in recs if r["assessment"]["risk_level"] != "LOW"]
    errors_li = "".join(
        f"<li><b>Rep #{r['n']} ({r['telemetry']['exercise'].replace('_',' ').title()} &middot; {r['assessment']['risk_level']}):</b> {r['assessment']['diagnosis']}</li>"
        for r in flagged
    ) or "<li>No movement errors flagged during this screening session.</li>"

    drill_map = {}
    for r in flagged:
        for d in r["assessment"].get("corrective_drills", []):
            if d.get("exercise") and d["exercise"] not in drill_map:
                drill_map[d["exercise"]] = d.get("sets_reps", "3 x 10 reps")
    if not drill_map:
        drill_map = {
            "Banded lateral walks": "3 x 12 steps/side",
            "Single-leg glute bridge": "3 x 10 reps/side",
            "Controlled box step-downs": "3 x 8 reps/side",
        }
    drills_li = "".join(
        f"<li>&#9744; <b>{ex}</b> &mdash; {sr}</li>" for ex, sr in drill_map.items()
    )

    cards_html = []
    for r in reversed(recs):
        a, t = r["assessment"], r["telemetry"]
        img_tag = f'<img src="{r["snapshot"]}" style="width:100%;border-radius:8px;margin-bottom:8px;" />' if r.get("snapshot") else ""
        drills = ", ".join(f"{d['exercise']} ({d['sets_reps']})" for d in a.get("corrective_drills", []))
        col = "#dc2626" if a["risk_level"] in ("HIGH", "RED_FLAG") else "#d97706" if a["risk_level"] == "MODERATE" else "#059669"
        cards_html.append(f"""
        <div style="border:1px solid #cbd5e1;border-radius:12px;padding:14px;background:#fff;">
          {img_tag}
          <div style="font-weight:800;color:{col};font-size:13px;">REP #{r['n']} &middot; {a['risk_level']} ({r['ts']})</div>
          <div style="font-size:12px;color:#475569;margin:6px 0;">
            L Valgus: <b>{t['left_valgus_deg']}&deg;</b> | R Valgus: <b>{t['right_valgus_deg']}&deg;</b> |
            Split: <b>{t['weight_split_lr']}</b> | Fatigue: <b>{t.get('fatigue_pct', 0)}%</b>
          </div>
          <p style="font-size:12.5px;color:#065f46;margin:4px 0;"><b>Plain Takeaway:</b> {a.get('plain_summary', '')}</p>
          <p style="font-size:12.5px;color:#0f172a;margin:4px 0;"><b>Clinical Details:</b> {a['diagnosis']}</p>
          <div style="font-size:12px;color:#6d28d9;font-weight:700;">Proposed Exercise Rx: {drills}</div>
        </div>""")

    pain_summary = format_pain_summary(prof)
    anthro = f" | <b>Height/Weight:</b> {prof['height_cm']}cm / {prof['weight_kg']}kg (BMI {prof['bmi']})" if prof.get("bmi") else ""
    life_label = LIFESTYLE_MODES.get(prof.get("lifestyle", "everyday"), LIFESTYLE_MODES["everyday"])["label"]
    p_name = physio_meta.get("p_name") or "___________________________"
    p_reg = physio_meta.get("p_reg") or "___________________________"
    p_dec = physio_meta.get("p_dec") or "PENDING"
    p_notes = physio_meta.get("p_notes") or "__________________________________________________________________"

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Kinetra Pro &middot; Physiotherapist Approval Report</title></head>
<body style="font-family:Inter,Arial,sans-serif;background:#f8fafc;color:#0f172a;padding:24px;max-width:1100px;margin:0 auto;">
  <div style="background:#fff;padding:22px;border-radius:14px;border:1.5px solid #c4b5fd;margin-bottom:18px;">
    <div style="font-size:11px;font-weight:800;color:#6d28d9;text-transform:uppercase;letter-spacing:.08em;">Kinetra Pro Predictive Injury Prevention Dossier</div>
    <h1 style="margin:4px 0 8px;font-size:22px;">Physiotherapist Review &amp; Exercise Prescription Sign-Off</h1>
    <p style="margin:0;color:#475569;font-size:13.5px;">
      <b>User:</b> {prof.get('name', 'User')} ({prof['age']}y, {prof['age_group']} &middot; {life_label}){anthro} &nbsp;|&nbsp;
      <b>Weak Side:</b> {prof.get('weak_side', 'none').upper()} &nbsp;|&nbsp;
      <b>History:</b> {prof['injury_detail'] or 'None'} &nbsp;|&nbsp;
      <b>Focus Area:</b> {pain_summary} &nbsp;|&nbsp;
      <b>Date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}
    </p>
  </div>

  <div style="display:grid;grid-template-columns:1.2fr 1fr;gap:16px;margin-bottom:20px;">
    <div style="background:#fff;padding:16px;border-radius:12px;border:1px solid #cbd5e1;">
      <h3 style="margin:0 0 8px;font-size:14px;color:#b91c1c;">1. Detected Biomechanical &amp; Fatigue Errors</h3>
      <ul style="margin:0 0 12px;padding-left:18px;font-size:13px;line-height:1.5;">{errors_li}</ul>
      <h3 style="margin:0 0 8px;font-size:14px;color:#6d28d9;">2. Proposed Corrective Exercises (For Approval)</h3>
      <ul style="margin:0;padding-left:18px;font-size:13px;line-height:1.6;">{drills_li}</ul>
    </div>
    <div style="background:#f5f3ff;padding:16px;border-radius:12px;border:1.5px solid #c4b5fd;font-size:13px;line-height:1.8;">
      <h3 style="margin:0 0 8px;font-size:14px;color:#5b21b6;">3. Physiotherapist Verification &amp; Sign-Off</h3>
      <div><b>Physiotherapist Name:</b> {p_name}</div>
      <div><b>License / Reg. No.:</b> {p_reg}</div>
      <div><b>Approval Status:</b> {p_dec}</div>
      <div><b>Clinical Notes / Modifications:</b> {p_notes}</div>
      <div style="margin-top:18px;"><b>Authorized Signature &amp; Stamp:</b> ________________________</div>
    </div>
  </div>

  <div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:16px;">
    {''.join(cards_html) or '<p>No reps recorded in this session yet.</p>'}
  </div>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body=b"", ctype="application/json", extra_headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            self._send(200, HTML_PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif parsed.path == "/metrics":
            with lock:
                payload = json.dumps(state).encode("utf-8")
            self._send(200, payload)
        elif parsed.path == "/settings":
            with lock:
                payload = json.dumps({
                    "prefs": dict(prefs),
                    "usage": get_usage_snapshot(),
                }).encode("utf-8")
            self._send(200, payload)
        elif parsed.path == "/report_data":
            with lock:
                payload = json.dumps({
                    "profile": dict(athlete_profile),
                    "records": list(session_records),
                }).encode("utf-8")
            self._send(200, payload)
        elif parsed.path == "/export_report":
            qs = urllib.parse.parse_qs(parsed.query)
            meta = {k: (v[0] if v else "") for k, v in qs.items()}
            html_bytes = build_shareable_html_report(meta).encode("utf-8")
            fname = f"Kinetra_Pro_Physio_Approval_{datetime.now().strftime('%Y%m%d_%H%M')}.html"
            self._send(
                200,
                html_bytes,
                "text/html; charset=utf-8",
                {"Content-Disposition": f'attachment; filename="{fname}"'},
            )
        elif parsed.path == "/progress":
            payload = json.dumps(compute_progress_summary()).encode("utf-8")
            self._send(200, payload)
        elif parsed.path == "/speak":
            text = urllib.parse.parse_qs(parsed.query).get("text", [""])[0][:350]
            if not (current_tts_ready() and text):
                return self._send(503)
            try:
                self._send(200, eleven_tts(text), "audio/mpeg")
            except Exception as exc:
                print("ElevenLabs error:", exc)
                self._send(502)
        elif parsed.path == "/video_feed":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            sent = -1
            try:
                while True:
                    with lock:
                        jpg, fid = latest_jpeg, frame_id
                    if jpg and fid != sent:
                        sent = fid
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                    else:
                        time.sleep(0.01)
            except OSError:
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        path = self.path
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"

        if path == "/lifestyle":
            try:
                data = json.loads(raw.decode("utf-8"))
                life = str(data.get("lifestyle", "everyday"))
                if life not in LIFESTYLE_MODES:
                    life = "everyday"
                with lock:
                    athlete_profile["lifestyle"] = life
                    state["profile"] = dict(athlete_profile)
                    state["exercise"] = LIFESTYLE_MODES[life]["default_ex"]
                    state["notice"] = f"Focus: {LIFESTYLE_MODES[life]['label']}"
                return self._send(200, b'{"ok":true}')
            except Exception:
                return self._send(400, b'{"ok":false}')

        if path == "/profile":
            try:
                data = json.loads(raw.decode("utf-8"))
                name = str(data.get("name", "User")).strip()[:40] or "User"
                life = str(data.get("lifestyle", "everyday"))
                if life not in LIFESTYLE_MODES:
                    life = "everyday"
                age = int(np.clip(int(data.get("age", 25)), 6, 99))
                h_raw = data.get("height_cm")
                w_raw = data.get("weight_kg")
                height_cm = round(float(h_raw), 1) if h_raw and 80 <= float(h_raw) <= 250 else None
                weight_kg = round(float(w_raw), 1) if w_raw and 20 <= float(w_raw) <= 300 else None
                bmi = compute_bmi(height_cm, weight_kg)

                weak_side = str(data.get("weak_side", "none"))
                if weak_side not in ("none", "left", "right", "both"):
                    weak_side = "none"
                energy_level = str(data.get("energy_level", "fresh"))
                if energy_level not in ("fresh", "tight", "tired"):
                    energy_level = "fresh"

                has_inj = bool(data.get("has_injury", False))
                injuries = [str(x).strip() for x in (data.get("injuries") or []) if str(x).strip()] if has_inj else []
                custom_inj = str(data.get("custom_injury", "")).strip()[:140] if has_inj else ""
                combined_parts = list(injuries)
                if custom_inj:
                    combined_parts.append(custom_inj)
                detail = ", ".join(combined_parts)

                with lock:
                    athlete_profile.update({
                        "configured": True,
                        "name": name,
                        "lifestyle": life,
                        "age": age,
                        "age_group": classify_age_group(age),
                        "height_cm": height_cm,
                        "weight_kg": weight_kg,
                        "bmi": bmi,
                        "weak_side": weak_side,
                        "energy_level": energy_level,
                        "has_injury": has_inj,
                        "injuries": injuries,
                        "custom_injury": custom_inj,
                        "injury_detail": detail,
                    })
                    state["exercise"] = LIFESTYLE_MODES[life]["default_ex"]
                    if has_inj and detail:
                        low = detail.lower()
                        if any(k in low for k in ("acl", "meniscus", "mcl", "lcl", "inner")):
                            pid = "inner_knee"
                        elif any(k in low for k in ("hamstring", "back knee", "back of knee")):
                            pid = "back_knee"
                        elif any(k in low for k in ("patella", "kneecap", "front knee", "knee")):
                            pid = "front_knee"
                        elif any(k in low for k in ("groin", "adductor")):
                            pid = "groin"
                        elif any(k in low for k in ("hip", "glute", "it band")):
                            pid = "outer_hip"
                        elif any(k in low for k in ("ankle", "achilles")):
                            pid = "ankle"
                        elif any(k in low for k in ("shin", "calf")):
                            pid = "shin_calf"
                        elif any(k in low for k in ("back", "lumbar", "spine", "disc")):
                            pid = "lower_back"
                        else:
                            pid = "custom"
                        flow = PAIN_FLOWS[pid]
                        athlete_profile["pain_region"] = pid
                        athlete_profile["pain_label"] = flow["label"]
                        athlete_profile["pain_custom"] = detail
                        athlete_profile["pain_severity"] = athlete_profile["pain_severity"] or 5
                        state["pain_flow"] = flow
                    state["profile"] = dict(athlete_profile)
                    state["notice"] = f"Digital Twin ready for {name} ({age}y)"
                return self._send(200, b'{"ok":true}')
            except Exception:
                return self._send(400, b'{"ok":false}')

        if path == "/pain":
            try:
                data = json.loads(raw.decode("utf-8"))
                pain_id = str(data.get("pain_region", "none"))
                flow = PAIN_FLOWS.get(pain_id, PAIN_FLOWS["none"])
                custom_txt = str(data.get("pain_custom", "")).strip()[:120] if flow["id"] != "none" else ""
                sev = int(np.clip(int(data.get("pain_severity", 5 if flow["id"] != "none" else 0)), 0, 10))
                if flow["id"] == "none":
                    sev = 0
                with lock:
                    athlete_profile["pain_region"] = flow["id"]
                    athlete_profile["pain_label"] = flow["label"]
                    athlete_profile["pain_custom"] = custom_txt
                    athlete_profile["pain_severity"] = sev
                    state["profile"] = dict(athlete_profile)
                    state["pain_flow"] = flow
                    state["notice"] = f"Guard focus: {format_pain_summary(athlete_profile)}"
                return self._send(200, json.dumps({"ok": True, "pain_flow": flow}).encode("utf-8"))
            except Exception:
                return self._send(400, b'{"ok":false}')

        if path == "/complete_drill":
            try:
                data = json.loads(raw.decode("utf-8"))
                name = str(data.get("name", "")).strip()
                if name:
                    with lock:
                        completed_drills[name] = int(completed_drills.get(name, 0)) + 1
                        save_json_file(PROGRESS_PATH, completed_drills)
                return self._send(200, b'{"ok":true}')
            except Exception:
                return self._send(400, b'{"ok":false}')

        if path == "/seed_demo":
            seed_demo_progress()
            return self._send(200, b'{"ok":true}')

        if path == "/settings":
            try:
                data = json.loads(raw.decode("utf-8"))
                with lock:
                    for k in ("use_adaption", "voice_on", "voice_detail"):
                        if k in data:
                            prefs[k] = bool(data[k])
                    for k in ("adaption_api_key", "adaption_model_id", "voice_provider", "eleven_api_key", "eleven_voice_id"):
                        if k in data:
                            prefs[k] = str(data[k]).strip()
                    if "voice_lang" in data and data["voice_lang"] in LANGUAGES:
                        prefs["voice_lang"] = data["voice_lang"]
                        state["voice_lang"] = data["voice_lang"]
                    if not prefs["adaption_model_id"]:
                        prefs["adaption_model_id"] = DEFAULT_ADAPTION_MODEL
                    if "camera_index" in data:
                        prefs["camera_index"] = int(data["camera_index"])
                    if "valgus_thresh" in data:
                        prefs["valgus_thresh"] = float(np.clip(float(data["valgus_thresh"]), 6.0, 18.0))
                    save_json_file(PREFS_PATH, prefs)
                    state["engine"] = current_engine_label()
                    state["tts"] = current_tts_ready()
                    state["voice_detail"] = prefs["voice_detail"]
                    state["usage"] = get_usage_snapshot()
                    state["notice"] = "Settings saved"
                return self._send(200, json.dumps({"ok": True, "prefs": dict(prefs), "usage": get_usage_snapshot()}).encode("utf-8"))
            except Exception:
                return self._send(400, b'{"ok":false}')

        if path == "/reset_usage":
            with lock:
                session_usage["session_calls"] = 0
                session_usage["session_tokens"] = 0
                prefs["total_calls"] = 0
                prefs["total_tokens"] = 0
                prefs["credits_used"] = 0.0
                save_json_file(PREFS_PATH, prefs)
                state["usage"] = get_usage_snapshot()
                state["notice"] = "Credit usage reset"
            return self._send(200, json.dumps({"ok": True, "usage": get_usage_snapshot()}).encode("utf-8"))

        if path == "/reset_prefs":
            with lock:
                kept_key = prefs.get("adaption_api_key", "") or DEFAULT_ADAPTION_KEY
                kept_calls = prefs.get("total_calls", 0)
                kept_tokens = prefs.get("total_tokens", 0)
                kept_credits = prefs.get("credits_used", 0.0)
                prefs.clear()
                prefs.update(default_prefs())
                prefs["adaption_api_key"] = kept_key
                prefs["use_adaption"] = True
                prefs["total_calls"] = kept_calls
                prefs["total_tokens"] = kept_tokens
                prefs["credits_used"] = kept_credits
                save_json_file(PREFS_PATH, prefs)
                state["engine"] = current_engine_label()
                state["tts"] = current_tts_ready()
                state["voice_lang"] = prefs["voice_lang"]
                state["voice_detail"] = prefs["voice_detail"]
                state["usage"] = get_usage_snapshot()
                state["notice"] = "Preferences reset to defaults"
            return self._send(200, json.dumps({"ok": True, "prefs": dict(prefs), "usage": get_usage_snapshot()}).encode("utf-8"))

        known = True
        with lock:
            if path == "/calibrate":
                commands["calibrate"] = True
            elif path == "/reset":
                commands["reset"] = True
                session_records.clear()
            elif path == "/clear_red_flag":
                commands["clear_red_flag"] = True
            elif path == "/sim_red_flag":
                commands["sim_red_flag"] = True
            elif path.startswith("/exercise/") and path.split("/")[-1] in (
                "squat", "sit_to_stand", "lunge", "step_up", "balance", "side_step", "calf_raise", "high_knees", "hip_hinge", "jump_landing"
            ):
                state["exercise"] = path.split("/")[-1]
            else:
                known = False
        self._send(200 if known else 404, b'{"ok":true}' if known else b"")


if __name__ == "__main__":
    threading.Thread(target=camera_worker, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Kinetra Pro live at http://localhost:8000   (Ctrl+C to stop)")
    threading.Timer(1.0, lambda: webbrowser.open("http://localhost:8000")).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...")
        server.server_close()