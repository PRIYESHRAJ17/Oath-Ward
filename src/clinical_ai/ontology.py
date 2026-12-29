"""Offline Indian Clinical Ontology Normalizer (ICD-10, LOINC, SNOMED-CT, RxNorm, WHO ATC, ICMR NLEM)
& IST (+05:30) Interval-Preserving Timestamp Engine (Layer 3 — Pillar #1).
"""
from __future__ import annotations

import datetime as dt
import re
import threading
from typing import Any

IST = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")

# Offline canonical Indian clinical ontologies (EN + HI Devanagari/Hinglish + KN Kannada/Kanglish -> ICD-10 + SNOMED-CT)
CONDITION_ONTOLOGY: dict[str, dict[str, str]] = {}

# Structured condition catalog: (icd10, snomed, display, rare, category, terms_tuple)
# Every entry includes English, Hindi (Devanagari), Hinglish, Kannada (ಕನ್ನಡ), and Kanglish synonyms.
_CONDITION_CATALOG: tuple[tuple[str, str, str, str, str, tuple[str, ...]], ...] = (
    # --- Infectious Diseases ---
    ("A90", "38362002", "Dengue fever", "false", "infectious", (
        "dengue", "dengue fever", "डेंगू", "डेंगू बुखार", "dengue bukhar", "ಡೆಂಗ್ಯೂ", "ಡೆಂಗ್ಯೂ ಜ್ವರ", "dengue jwara",
    )),
    ("A01.0", "4834000", "Typhoid fever", "false", "infectious", (
        "typhoid", "typhoid fever", "enteric fever", "टाइफाइड", "मियादी बुखार", "miyadi bukhar", "typhoid bukhar",
        "ಟೈಫಾಯಿಡ್", "ವಿಷಮಶೀತ ಜ್ವರ", "typhoid jwara", "vishamasheeta jwara",
    )),
    ("B50.9", "61462000", "Plasmodium falciparum malaria", "false", "infectious", (
        "malaria", "falciparum malaria", "मलेरिया", "शीत ज्वर", "malaria bukhar", "ಮಲೇರಿಯಾ", "ಚಳಿ ಜ್ವರ", "malaria jwara", "chali jwara",
    )),
    ("B51.9", "194396009", "Plasmodium vivax malaria", "false", "infectious", (
        "vivax malaria", "benign tertian malaria", "विवैक्स मलेरिया", "vivax bukhar", "ವಿವ್ಯಾಕ್ಸ್ ಮಲೇರಿಯಾ", "vivax jwara",
    )),
    ("A92.0", "111864006", "Chikungunya virus disease", "false", "infectious", (
        "chikungunya", "चिकनगुनिया", "chikungunya bukhar", "ಚಿಕನ್‌ಗುನ್ಯಾ", "ಚಿಕನ್ಗುನ್ಯಾ", "chikungunya jwara",
    )),
    ("A15.0", "154283005", "Pulmonary tuberculosis", "false", "infectious", (
        "tuberculosis", "pulmonary tuberculosis", "tb", "तपेदिक", "क्षय रोग", "यक्ष्मा", "tapedik", "kshaya",
        "ಕ್ಷಯ ರೋಗ", "ಕ್ಷಯ", "kshaya roga", "tb roga",
    )),
    ("A18.9", "423997005", "Extrapulmonary tuberculosis", "false", "infectious", (
        "extrapulmonary tuberculosis", "extrapulmonary tb", "lymph node tb", "अतिरिक्त फुफ्फुसीय तपेदिक",
        "ganth wali tb", "ಶ್ವಾಸಕೋಶೇತರ ಕ್ಷಯ", "gantu kshaya",
    )),
    ("U84.3", "423092005", "Multidrug-resistant tuberculosis", "false", "infectious", (
        "mdr-tb", "multidrug resistant tuberculosis", "multi-drug resistant tb", "बहु-औषधि प्रतिरोधी तपेदिक",
        "mdr tapedik", "ಬಹು-ಔಷಧ ಪ್ರತಿರೋಧಕ ಕ್ಷಯ", "mdr kshaya",
    )),
    ("A27.9", "77377001", "Leptospirosis", "true", "infectious", (
        "leptospirosis", "weil disease", "लेप्टोस्पायरोसिस", "चूहा ज्वर", "chuha jwara", "ಲೆಪ್ಟೊಸ್ಪೈರೋಸಿಸ್", "ಇಲಿ ಜ್ವರ", "ili jwara",
    )),
    ("B33.8", "406597005", "Nipah virus encephalitis", "true", "infectious", (
        "nipah", "nipah encephalitis", "निपाह", "निपाह वायरस", "nipah bukhar", "ನಿಪಾ", "ನಿಪಾ ವೈರಸ್", "nipah jwara",
    )),
    ("B55.0", "17230000", "Visceral leishmaniasis", "true", "infectious", (
        "kala-azar", "visceral leishmaniasis", "कालाजार", "काला अजार", "kala azar bukhar", "ಕಾಲಾ ಅಜರ್", "kala azar roga",
    )),
    ("A83.0", "52947006", "Japanese encephalitis", "false", "infectious", (
        "japanese encephalitis", "जापानी इंसेफेलाइटिस", "दिमागी बुखार", "dimagi bukhar", "ಜಪಾನೀಸ್ ಎನ್ಸೆಫಾಲಿಟಿಸ್", "ಮೆದುಳು ಜ್ವರ", "medulu jwara",
    )),
    ("A00.9", "63650001", "Cholera", "false", "infectious", (
        "cholera", "हैजा", "haiza", "ಕಾಲರಾ", "ವಾಂತಿ ಭೇದಿ", "kalara", "vanti bhedi",
    )),
    ("A75.3", "43364001", "Scrub typhus", "false", "infectious", (
        "scrub typhus", "स्क्रब टाइफस", "पिसू बुखार", "pisu bukhar", "ಸ್ಕ್ರಬ್ ಟೈಫಸ್", "scrub typhus jwara",
    )),
    ("J18.9", "233604007", "Pneumonia", "false", "infectious", (
        "pneumonia", "community acquired pneumonia", "निमोनिया", "फेफड़ों में संक्रमण", "phephde ka sankraman",
        "ನ್ಯುಮೋನಿಯಾ", "ಶ್ವಾಸಕೋಶದ ಸೋಂಕು", "shwasakoshada sonku",
    )),
    ("N39.0", "68566005", "Urinary tract infection", "false", "infectious", (
        "urinary tract infection", "uti", "मूत्र पथ संक्रमण", "पेशाब में संक्रमण", "peshab mein jalan",
        "ಮೂತ್ರನಾಳದ ಸೋಂಕು", "mootranalada sonku", "uti sonku",
    )),
    ("A09", "25374005", "Acute gastroenteritis", "false", "infectious", (
        "gastroenteritis", "acute gastroenteritis", "dysentery", "आंत्रशोथ", "दस्त", "dast aur ulti",
        "ಗ್ಯಾಸ್ಟ್ರೋಎಂಟರೈಟಿಸ್", "ಭೇದಿ", "hotte bhedi",
    )),
    ("B16.9", "66071002", "Acute hepatitis B", "false", "infectious", (
        "hepatitis b", "हेपेटाइटिस बी", "काला पीलिया", "kala piliya", "ಹೆಪಟೈಟಿಸ್ ಬಿ", "kappu kamale",
    )),
    ("B18.2", "50711007", "Chronic viral hepatitis C", "false", "infectious", (
        "hepatitis c", "हेपेटाइटिस सी", "hepatitis c sankraman", "ಹೆಪಟೈಟಿಸ್ ಸಿ", "hepatitis c sonku",
    )),
    ("B24", "86406008", "Human immunodeficiency virus disease", "false", "infectious", (
        "hiv", "hiv infection", "एचआईवी", "एड्स", "hiv sankraman", "ಎಚ್ಐವಿ", "ಏಡ್ಸ್", "hiv sonku",
    )),
    ("U07.1", "840539006", "COVID-19", "false", "infectious", (
        "covid-19", "covid", "sars-cov-2", "कोविड-19", "कोरोना", "corona sankraman", "ಕೋವಿಡ್-19", "ಕೊರೊನಾ", "corona sonku",
    )),
    ("A41.9", "91302008", "Sepsis", "false", "infectious", (
        "sepsis", "septicemia", "सेप्सिस", "रक्त संक्रमण", "rakta sankraman", "ಸೆಪ್ಸಿಸ್", "ರಕ್ತದ ಸೋಂಕು", "raktada sonku",
    )),
    ("G03.9", "7180009", "Meningitis", "false", "infectious", (
        "meningitis", "मस्तिष्क ज्वर", "दिमाग की झिल्ली में सूजन", "mastishk jwar", "ಮೆನಿಂಜೈಟಿಸ್", "ಮೆದುಳು ಪೊರೆ ಉರಿಯೂತ", "medulu pore uriyuta",
    )),
    ("B74.9", "30184003", "Lymphatic filariasis", "false", "infectious", (
        "filariasis", "elephantiasis", "फाइलेरिया", "हाथीपांव", "hathipaon", "ಫೈಲೇರಿಯಾ", "ಆನೆಕಾಲು ರೋಗ", "anekalu roga",
    )),
    ("A82.9", "14168008", "Rabies", "false", "infectious", (
        "rabies", "रेबीज", "कुत्ते के काटने का ज्वर", "kutte katne ka jwar", "ರೇಬೀಸ್", "ಹುಚ್ಚುನಾಯಿ ರೋಗ", "huchunayi roga",
    )),
    ("A30.9", "81004002", "Leprosy (Hansen disease)", "false", "infectious", (
        "leprosy", "hansen disease", "कुष्ठ रोग", "कोढ़", "kushtha roga", "ಕುಷ್ಠ ರೋಗ", "kushta roga",
    )),
    # --- Non-Communicable Diseases (NCDs) & Rare Genetic/Neurologic ---
    ("E11.9", "44054006", "Type 2 diabetes mellitus", "false", "ncd", (
        "diabetes", "type 2 diabetes", "t2dm", "diabetes mellitus", "मधुमेह", "शुगर की बीमारी", "madhumeha", "sugar bimari",
        "ಮಧುಮೇಹ", "ಸಕ್ಕರೆ ಕಾಯಿಲೆ", "sakkare kayile",
    )),
    ("E10.9", "46635009", "Type 1 diabetes mellitus", "false", "ncd", (
        "type 1 diabetes", "t1dm", "टाइप 1 मधुमेह", "बचपन का मधुमेह", "type 1 madhumeha", "ಟೈಪ್ 1 ಮಧುಮೇಹ", "type 1 sakkare kayile",
    )),
    ("I10", "38341003", "Essential hypertension", "false", "ncd", (
        "hypertension", "high blood pressure", "htn", "उच्च रक्तचाप", "बीपी की बीमारी", "uchcha raktachap", "high bp",
        "ಅಧಿಕ ರಕ್ತದೊತ್ತಡ", "ರಕ್ತದೊತ್ತಡ", "adhika raktadottada", "raktadottada",
    )),
    ("I25.1", "53741008", "Coronary artery disease", "false", "ncd", (
        "coronary artery disease", "cad", "ischemic heart disease", "कोरोनरी धमनी रोग", "दिल की नस में रुकावट",
        "dil ki nas rukawat", "ಹೃದಯ ರಕ್ತನಾಳ ಕಾಯಿಲೆ", "hrudaya raktanala kayile",
    )),
    ("I21.9", "22298006", "Acute myocardial infarction", "false", "ncd", (
        "myocardial infarction", "heart attack", "stemi", "nstemi", "दिल का दौरा", "हृदयाघात", "dil ka daura",
        "ಹೃದಯಾಘಾತ", "hrudayaghata",
    )),
    ("I50.9", "84114007", "Heart failure", "false", "ncd", (
        "heart failure", "congestive heart failure", "chf", "हृदय विफलता", "दिल कमजोर होना", "hridaya viphaltata",
        "ಹೃದಯ ವೈಫಲ್ಯ", "hrudaya vaiphalya",
    )),
    ("I48.9", "49436004", "Atrial fibrillation", "false", "ncd", (
        "atrial fibrillation", "afib", "अलिंद फिब्रिलेशन", "दिल की अनियमित धड़कन", "aniyamit dhadkan",
        "ಏಟ್ರಿಯಲ್ ಫಿಬ್ರಿಲೇಷನ್", "hrudaya badiyta vyatyasa",
    )),
    ("I63.9", "422504002", "Ischemic stroke", "false", "ncd", (
        "ischemic stroke", "stroke", "cerebrovascular accident", "लकवा", "पक्षाघात", "मस्तिष्क आघात", "lakwa", "pakshaghata",
        "ಪಾರ್ಶ್ವವಾಯು", "ಮಿದುಳು ಆಘಾತ", "parshvavayu",
    )),
    ("J45.9", "195967001", "Asthma", "false", "ncd", (
        "asthma", "bronchial asthma", "दमा", "अस्थमा", "सांस फूलना", "dama", "saans phoolna",
        "ಅಸ್ತಮಾ", "ಉಬ್ಬಸ", "ubbasu", "usirata tondare",
    )),
    ("J44.9", "13645005", "Chronic obstructive pulmonary disease", "false", "ncd", (
        "copd", "chronic obstructive pulmonary disease", "emphysema", "क्रॉनिक ब्रोंकाइटिस", "फेफड़ों की पुरानी बीमारी",
        "purana dama", "ದೀರ್ಘಕಾಲದ ಶ್ವಾಸಕೋಶ ಕಾಯಿಲೆ", "deerghakala shwasakosha kayile",
    )),
    ("N18.9", "709044004", "Chronic kidney disease", "false", "ncd", (
        "ckd", "chronic kidney disease", "गुर्दे की पुरानी बीमारी", "क्रोनिक किडनी रोग", "gurde ki bimari",
        "ದೀರ್ಘಕಾಲದ ಮೂತ್ರಪಿಂಡ ಕಾಯಿಲೆ", "mootrapinda kayile",
    )),
    ("N17.9", "14669001", "Acute kidney injury", "false", "ncd", (
        "acute kidney injury", "aki", "acute renal failure", "अचानक गुर्दा विफलता", "gurde ki chot",
        "ತೀವ್ರ ಮೂತ್ರಪಿಂಡ ವೈಫಲ್ಯ", "teevra mootrapinda vaiphalya",
    )),
    ("E03.9", "40930008", "Hypothyroidism", "false", "ncd", (
        "hypothyroidism", "हाइपोथायरायडिज्म", "थायराइड की कमी", "thyroid ki kami", "ಹೈಪೋಥೈರಾಯ್ಡಿಸಮ್", "ಥೈರಾಯಿಡ್ ಕೊರತೆ", "thyroid korate",
    )),
    ("E05.9", "34486009", "Hyperthyroidism", "false", "ncd", (
        "hyperthyroidism", "हाइपरथायरायडिज्म", "अतिगलग्रंथि", "thyroid badhna", "ಹೈಪರ್‌ಥೈರಾಯ್ಡಿಸಮ್", "ಥೈರಾಯಿಡ್ ಹೆಚ್ಚಳ", "thyroid hechala",
    )),
    ("E78.5", "370992007", "Dyslipidemia", "false", "ncd", (
        "dyslipidemia", "hyperlipidemia", "high cholesterol", "कोलेस्ट्रॉल बढ़ना", "उच्च कोलेस्ट्रॉल", "cholesterol badhna",
        "ಡಿಸ್ಲಿಪಿಡೆಮಿಯಾ", "ಕೊಲೆಸ್ಟ್ರಾಲ್ ಹೆಚ್ಚಳ", "cholesterol hechala",
    )),
    ("D50.9", "87522002", "Iron deficiency anemia", "false", "ncd", (
        "anemia", "iron deficiency anemia", "anaemia", "रक्ताल्पता", "खून की कमी", "एनीमिया", "khoon ki kami",
        "ರಕ್ತಹೀನತೆ", "rakta heenathe",
    )),
    ("K74.6", "19943007", "Cirrhosis of liver", "false", "ncd", (
        "cirrhosis", "liver cirrhosis", "जिगर सिरोसिस", "यकृत का सिरोसिस", "jigar kharab hona",
        "ಯಕೃತ್ತಿನ ಸಿರೋಸಿಸ್", "yakrit cirrhosis",
    )),
    ("K27.9", "13200003", "Peptic ulcer disease", "false", "ncd", (
        "peptic ulcer", "gastric ulcer", "पेट का अल्सर", "छाला", "pet ka ulcer", "ಹೊಟ್ಟೆ ಹುಣ್ಣು", "hotte hunnu",
    )),
    ("K21.9", "235595009", "Gastroesophageal reflux disease", "false", "ncd", (
        "gerd", "acid reflux", "अम्लपित्त", "खट्टी डकार", "khatti dakar", "ಆಮ್ಲೀಯತೆ", "ಹುಳಿ ತೇಗು", "huli tegu",
    )),
    ("G40.9", "84757009", "Epilepsy", "false", "ncd", (
        "epilepsy", "seizure disorder", "मिर्गी", "दौरे पड़ना", "mirgi", "ಮೂರ್ಛೆ ರೋಗ", "ಅಪಸ್ಮಾರ", "moorche roga",
    )),
    ("G43.9", "37796009", "Migraine", "false", "ncd", (
        "migraine", "अधकपारी", "माइग्रेन", "आधे सिर का दर्द", "adhakapari", "ಮೈಗ್ರೇನ್", "ಅರೆತಲೆನೋವು", "aretalenovu",
    )),
    ("G20", "49049000", "Parkinson disease", "false", "ncd", (
        "parkinson", "parkinson disease", "पार्किंसन रोग", "कंपवात", "kampavat", "ಪಾರ್ಕಿನ್ಸನ್ ಕಾಯಿಲೆ", "ನಡುಕ ರೋಗ", "naduka roga",
    )),
    ("M06.9", "69896004", "Rheumatoid arthritis", "false", "ncd", (
        "rheumatoid arthritis", "गठिया", "संधिवात", "gathiya", "ಸಂಧಿವಾತ", "ಕೀಲು ನೋವು ರೋಗ", "keelu novu roga",
    )),
    ("M19.9", "396275006", "Osteoarthritis", "false", "ncd", (
        "osteoarthritis", "ऑस्टियोआर्थराइटिस", "जोड़ों का घिसना", "jodon ka ghisna", "ಅಸ್ಥಿಸಂಧಿವಾತ", "ಮೂಳೆ ಸವೆತ", "moole saveta",
    )),
    ("H26.9", "193570009", "Cataract", "false", "ncd", (
        "cataract", "मोतियाबिंद", "motiyabind", "ಕಣ್ಣಿನ ಪೊರೆ", "kannina pore",
    )),
    ("H40.9", "23986001", "Glaucoma", "false", "ncd", (
        "glaucoma", "काला मोतिया", "ग्लूकोमा", "kala motiya", "ಗ್ಲುಕೋಮಾ", "ಕಣ್ಣಿನ ಒತ್ತಡ ರೋಗ", "kannina ottada roga",
    )),
    ("D57.1", "417357006", "Sickle-cell disease without crisis", "true", "ncd", (
        "sickle cell", "sickle cell disease", "सिकल सेल", "सिकल सेल रोग", "sickle cell bimari",
        "ಸಿಕಲ್ ಸೆಲ್", "ಕುಡಗೋಲು ಕಣ ರಕ್ತಹೀನತೆ", "kudugolu kana rakta heenathe",
    )),
    ("D56.1", "65959000", "Beta thalassemia", "true", "ncd", (
        "thalassemia", "beta thalassemia", "थैलेसीमिया", "बीटा थैलेसीमिया", "thalassemia bimari",
        "ಥಲಸ್ಸೆಮಿಯಾ", "ಬೀಟಾ ಥಲಸ್ಸೆಮಿಯಾ", "thalassemia roga",
    )),
    ("E83.01", "88518009", "Wilson disease", "true", "ncd", (
        "wilson", "wilson disease", "विल्सन रोग", "तांबा चयापचय विकार", "wilson bimari",
        "ವಿಲ್ಸನ್ ಕಾಯಿಲೆ", "ವಿಲ್ಸನ್ ರೋಗ", "wilson kayile",
    )),
    ("G61.0", "40956001", "Guillain-Barre syndrome", "true", "ncd", (
        "guillain-barre", "guillain barre syndrome", "गिलैन-बैरे सिंड्रोम", "गुइलेन बैरे", "guillain barre rog",
        "ಗಿಲೆನ್-ಬ್ಯಾರೆ ಸಿಂಡ್ರೋಮ್", "ಗಿಲೆನ್ ಬ್ಯಾರೆ ರೋಗ", "guillain barre kayile",
    )),
    # --- Maternal & Pediatric Conditions ---
    ("O14.9", "398254007", "Pre-eclampsia", "false", "maternal_pediatric", (
        "pre-eclampsia", "preeclampsia", "प्री-एक्लम्पसिया", "गर्भावस्था में उच्च रक्तचाप", "garbhavastha uchcha raktachap",
        "ಪ್ರಿ-ಎಕ್ಲಾಂಪ್ಸಿಯಾ", "ಗರ್ಭಾವಸ್ಥೆಯ ಅಧಿಕ ರಕ್ತದೊತ್ತಡ", "garbhavastha raktadottada",
    )),
    ("O15.9", "15938005", "Eclampsia", "false", "maternal_pediatric", (
        "eclampsia", "एक्लम्पसिया", "प्रसवक्षेप", "prasavakshep", "ಎಕ್ಲಾಂಪ್ಸಿಯಾ", "ಗರ್ಭಾವಸ್ಥೆಯ ಮೂರ್ಛೆ", "garbhavastha moorche",
    )),
    ("O24.4", "11687002", "Gestational diabetes mellitus", "false", "maternal_pediatric", (
        "gestational diabetes", "gdm", "गर्भकालीन मधुमेह", "garbhakalin madhumeha",
        "ಗರ್ಭಾವಸ್ಥೆಯ ಮಧುಮೇಹ", "garbhavastha sakkare kayile",
    )),
    ("O72.1", "47821001", "Postpartum hemorrhage", "false", "maternal_pediatric", (
        "postpartum hemorrhage", "pph", "प्रसवोत्तर रक्तस्राव", "prasavottar raktasrav",
        "ಪ್ರಸವಾನಂತರದ ರಕ್ತಸ್ರಾವ", "prasava raktasrava",
    )),
    ("O99.0", "199187009", "Anemia complicating pregnancy", "false", "maternal_pediatric", (
        "anemia in pregnancy", "maternal anemia", "गर्भावस्था में एनीमिया", "garbhavastha mein khoon ki kami",
        "ಗರ್ಭಾವಸ್ಥೆಯಲ್ಲಿ ರಕ್ತಹೀನತೆ", "garbhavastha rakta heenathe",
    )),
    ("P36.9", "72255008", "Neonatal sepsis", "false", "maternal_pediatric", (
        "neonatal sepsis", "नवजात सेप्सिस", "नवजात शिशु संक्रमण", "navajat sankraman",
        "ನವಜಾತ ಶಿಶು ಸೆಪ್ಸಿಸ್", "navajata shishu sonku",
    )),
    ("P59.9", "387712008", "Neonatal jaundice", "false", "maternal_pediatric", (
        "neonatal jaundice", "नवजात पीलिया", "navajat piliya", "ನವಜಾತ ಶಿಶು ಕಾಮಾಲೆ", "navajata kamale",
    )),
    ("P07.1", "276610007", "Low birth weight", "false", "maternal_pediatric", (
        "low birth weight", "lbw", "जन्म के समय कम वजन", "kam vajan shishu",
        "ಕಡಿಮೆ ಜನನ ತೂಕ", "kadime janana tooka",
    )),
    ("E43", "29044004", "Severe acute malnutrition", "false", "maternal_pediatric", (
        "severe acute malnutrition", "गंभीर तीव्र कुपोषण", "gambhir kuposhan",
        "ತೀವ್ರ ತೀಕ್ಷ್ಣ ಅಪೌಷ್ಟಿಕತೆ", "teevra apoushtikate",
    )),
    ("E46", "2492009", "Protein-energy malnutrition", "false", "maternal_pediatric", (
        "malnutrition", "protein-energy malnutrition", "कुपोषण", "kuposhan", "ಅಪೌಷ್ಟಿಕತೆ", "apoushtikate",
    )),
    ("J21.9", "4120002", "Acute bronchiolitis", "false", "maternal_pediatric", (
        "bronchiolitis", "ब्रोंकियोलाइटिस", "शिशु श्वास नली सूजन", "shishu shwas nali sujan",
        "ಬ್ರಾಂಕಿಯೋಲೈಟಿಸ್", "shishu shwasanala uriyuta",
    )),
    ("R56.0", "41497008", "Febrile seizures", "false", "maternal_pediatric", (
        "febrile seizures", "बुखार के दौरे", "bukhar ke daure", "ಜ್ವರದ ಮೂರ್ಛೆ", "jwarada moorche",
    )),
    # --- Oncology ---
    ("C50.9", "254837009", "Breast carcinoma", "false", "oncology", (
        "breast cancer", "breast carcinoma", "स्तन कैंसर", "stan cancer", "ಸ್ತನ ಕ್ಯಾನ್ಸರ್", "stana cancer",
    )),
    ("C53.9", "363354003", "Cervical carcinoma", "false", "oncology", (
        "cervical cancer", "cervical carcinoma", "गर्भाशय ग्रीवा कैंसर", "garbhashaya griva cancer",
        "ಗರ್ಭಕಂಠದ ಕ್ಯಾನ್ಸರ್", "garbhakantha cancer",
    )),
    ("C06.9", "363505006", "Oral cavity carcinoma", "false", "oncology", (
        "oral cancer", "mouth cancer", "मुंह का कैंसर", "muh ka cancer", "ಬಾಯಿ ಕ್ಯಾನ್ಸರ್", "bayi cancer",
    )),
    ("C34.9", "93880001", "Lung carcinoma", "false", "oncology", (
        "lung cancer", "lung carcinoma", "फेफड़ों का कैंसर", "phephdon ka cancer", "ಶ್ವಾಸಕೋಶದ ಕ್ಯಾನ್ಸರ್", "shwasakosha cancer",
    )),
    ("C18.9", "363406005", "Colorectal carcinoma", "false", "oncology", (
        "colon cancer", "colorectal cancer", "आंत का कैंसर", "ant ka cancer", "ಕರುಳಿನ ಕ್ಯಾನ್ಸರ್", "karulina cancer",
    )),
    ("C16.9", "363349007", "Gastric carcinoma", "false", "oncology", (
        "gastric cancer", "stomach cancer", "पेट का कैंसर", "pet ka cancer", "ಜಠರದ ಕ್ಯಾನ್ಸರ್", "jatharada cancer",
    )),
    ("C92.0", "91861009", "Acute myeloid leukemia", "false", "oncology", (
        "acute myeloid leukemia", "aml", "तीव्र माइलॉयड ल्यूकेमिया", "rakt cancer", "ತೀವ್ರ ರಕ್ತ ಕ್ಯಾನ್ಸರ್", "teevra rakta cancer",
    )),
    ("C92.1", "92818009", "Chronic myeloid leukemia", "false", "oncology", (
        "chronic myeloid leukemia", "cml", "क्रोनिक माइलॉयड ल्यूकेमिया", "purana rakt cancer", "ದೀರ್ಘಕಾಲದ ರಕ್ತ ಕ್ಯಾನ್ಸರ್", "deerghakala rakta cancer",
    )),
    ("C81.9", "118599009", "Hodgkin lymphoma", "false", "oncology", (
        "hodgkin lymphoma", "हॉजकिन लिंफोमा", "लिम्फ नोड कैंसर", "lymphoma cancer", "ಹಾಡ್ಜ್ಕಿನ್ ಲಿಂಫೋಮಾ", "lymphoma kayile",
    )),
    ("C22.0", "109841003", "Hepatocellular carcinoma", "false", "oncology", (
        "hepatocellular carcinoma", "liver cancer", "यकृत कैंसर", "jigar ka cancer", "ಯಕೃತ್ತಿನ ಕ್ಯಾನ್ಸರ್", "yakrit cancer",
    )),
    # --- Psychiatry & Mental Health ---
    ("F32.9", "35489007", "Major depressive disorder", "false", "psychiatry", (
        "depression", "major depressive disorder", "अवसाद", "उदासी रोग", "avasad", "ಖಿನ್ನತೆ", "khinnathe",
    )),
    ("F41.1", "21897009", "Generalized anxiety disorder", "false", "psychiatry", (
        "anxiety disorder", "generalized anxiety", "चिंता विकार", "घबराहट रोग", "chinta vikar", "ಆತಂಕ ಕಾಯಿಲೆ", "atanka kayile",
    )),
    ("F20.9", "58214004", "Schizophrenia", "false", "psychiatry", (
        "schizophrenia", "सिज़ोफ्रेनिया", "मनोविदलता", "manovidalata", "ಸ್ಕಿಜೋಫ್ರೇನಿಯಾ", "ಮನೋವಿಕಲತೆ", "manovikalate",
    )),
    ("F31.9", "13746004", "Bipolar affective disorder", "false", "psychiatry", (
        "bipolar disorder", "द्विध्रुवी विकार", "bipolar vikar", "ಬೈಪೋಲಾರ್ ಕಾಯಿಲೆ", "bipolar kayile",
    )),
    ("F10.2", "66590003", "Alcohol dependence syndrome", "false", "psychiatry", (
        "alcohol dependence", "alcoholism", "शराब की लत", "madyapan lat", "ಮದ್ಯಪಾನ ವ್ಯಸನ", "madyapana vyasana",
    )),
    ("F42.9", "191736004", "Obsessive-compulsive disorder", "false", "psychiatry", (
        "obsessive-compulsive disorder", "ocd", "मनोग्रसित बाध्यता विकार", "ocd vikar", "ಒಸಿಡಿ ಕಾಯಿಲೆ", "gili kayile",
    )),
    ("F43.1", "47505003", "Post-traumatic stress disorder", "false", "psychiatry", (
        "post-traumatic stress disorder", "ptsd", "आघातजन्य तनाव विकार", "ptsd vikar", "ಆಘಾತದ ಒತ್ತಡ ಕಾಯಿಲೆ", "ptsd kayile",
    )),
    # --- Trauma, Poisoning & Emergency ---
    ("S06.9", "127295002", "Traumatic brain injury", "false", "trauma", (
        "traumatic brain injury", "tbi", "head injury", "सिर की चोट", "मस्तिष्क आघात चोट", "sir ki chot",
        "ತಲೆಗೆ ಗಾಯ", "ಮೆದುಳಿನ ಗಾಯ", "tale gaya",
    )),
    ("S72.9", "71620000", "Femur fracture", "false", "trauma", (
        "femur fracture", "thigh bone fracture", "जांघ की हड्डी टूटना", "jangh ki haddi tootna",
        "ತೊಡೆಯ ಮೂಳೆ ಮುರಿತ", "tode moole murita",
    )),
    ("T30.0", "125666000", "Thermal burn", "false", "trauma", (
        "thermal burn", "burn injury", "जलने की चोट", "आग से झुलसना", "jalne ki chot", "ಸುಟ್ಟ ಗಾಯ", "sutta gaya",
    )),
    ("T63.0", "242802003", "Snakebite envenomation", "false", "trauma", (
        "snakebite", "snake bite", "सर्पदंश", "सांप काटना", "saanp katna", "ಹಾವು ಕಡಿತ", "havu kadita",
    )),
    ("T60.0", "70042005", "Organophosphate poisoning", "false", "trauma", (
        "organophosphate poisoning", "pesticide poisoning", "कीटनाशक विषाक्तता", "जहर पीना", "keetnashak vish",
        "ಕೀಟನಾಶಕ ವಿಷಬಾಧೆ", "vishabadhe",
    )),
    ("T07", "213328003", "Polytrauma", "false", "trauma", (
        "polytrauma", "multiple injuries", "बहु-आघात", "गंभीर दुर्घटना चोट", "bahu chot", "ಬಹು ಅಂಗ ಗಾಯ", "bahu gaya",
    )),
    ("R57.1", "39461002", "Hypovolemic / hemorrhagic shock", "false", "trauma", (
        "hemorrhagic shock", "hypovolemic shock", "रक्तस्रावी सदमा", "khoon bahne ka sadma",
        "ರಕ್ತಸ್ರಾವ ಆಘಾತ", "raktasrava aghata",
    )),
    ("T78.2", "39579001", "Anaphylaxis", "false", "trauma", (
        "anaphylaxis", "anaphylactic shock", "एनाफिलेक्सिस", "तीव्र एलर्जी आघात", "teevra allergy sadma",
        "ಅನಾಫಿಲ್ಯಾಕ್ಸಿಸ್", "ತೀವ್ರ ಅಲರ್ಜಿ ಆಘಾತ", "teevra allergy aghata",
    )),
)

for _icd10, _snomed, _disp, _rare, _cat, _terms in _CONDITION_CATALOG:
    _meta = {
        "icd10": _icd10,
        "snomed": _snomed,
        "display": _disp,
        "rare": _rare,
        "category": _cat,
    }
    for _t in _terms:
        CONDITION_ONTOLOGY[_t] = dict(_meta)

# Offline LOINC Lab Tests (with canonical units and clinical reference ranges)
LAB_LOINC_ONTOLOGY: dict[str, dict[str, str]] = {}

_LAB_CATALOG: tuple[tuple[str, str, str, str, tuple[str, ...]], ...] = (
    ("4548-4", "Hemoglobin A1c/Hemoglobin.total in Blood", "%", "4.0-5.6 %", ("hba1c", "glycated hemoglobin", "एचबीए1सी", "ಎಚ್‌ಬಿಎ1ಸಿ", "ಎಚ್ಬಿಎ1ಸಿ")),
    ("777-3", "Platelets [#/volume] in Blood", "10*3/uL", "150-450 10*3/uL", ("platelet", "platelets", "platelet count", "प्लेटलेट", "ಪ್ಲೇಟ್‌ಲೆಟ್", "ಪ್ಲೇಟ್ಲೆಟ್")),
    ("718-7", "Hemoglobin [Mass/volume] in Blood", "g/dL", "12.0-17.5 g/dL", ("hemoglobin", "haemoglobin", "hb", "hgb", "हीमोग्लोबिन", "ಹಿಮೋಗ್ಲೋಬಿನ್")),
    ("2160-0", "Creatinine [Mass/volume] in Serum or Plasma", "mg/dL", "0.6-1.3 mg/dL", ("creatinine", "serum creatinine", "क्रिएटिनिन", "ಕ್ರಿಯೇಟಿನೈನ್")),
    ("59408-5", "Oxygen saturation in Arterial blood by Pulse oximetry", "%", "95-100 %", ("spo2", "oxygen saturation", "पल्स ऑक्सीमेट्री", "ಆಮ್ಲಜನಕ ಶೇಕಡಾವಾರು")),
    ("85354-9", "Blood pressure panel", "mm[Hg]", "90/60-120/80 mmHg", ("bp", "blood pressure", "रक्तचाप", "ರಕ್ತದೊತ್ತಡ")),
    ("75377-2", "Dengue virus NS1 Ag [Presence] in Serum", "{pos/neg}", "Negative", ("ns1", "dengue ns1", "ns1 antigen", "एनएस1 एंटीजन", "ಎನ್ಎಸ್1 ಪರೀಕ್ಷೆ")),
    ("62238-1", "Glomerular filtration rate/1.73 sq M", "mL/min/1.73m2", ">= 90 mL/min/1.73m2", ("egfr", "glomerular filtration rate", "ईजीएफआर")),
    ("6690-2", "Leukocytes [#/volume] in Blood", "10*3/uL", "4.0-11.0 10*3/uL", ("wbc", "total leukocyte count", "tlc", "श्वेत रक्त कणिका", "ಬಿಳಿ ರಕ್ತ ಕಣ")),
    ("789-8", "Erythrocytes [#/volume] in Blood", "10*6/uL", "4.2-5.9 10*6/uL", ("rbc", "red blood cell count", "लाल रक्त कणिका", "ಕೆಂಪು ರಕ್ತ ಕಣ")),
    ("4544-3", "Hematocrit [Volume Fraction] of Blood", "%", "36-50 %", ("hematocrit", "pcv", "packed cell volume")),
    ("787-2", "MCV [Entitic volume] by Automated count", "fL", "80-100 fL", ("mcv", "mean corpuscular volume")),
    ("4537-7", "Erythrocyte sedimentation rate", "mm/h", "0-20 mm/h", ("esr", "sedimentation rate")),
    ("1988-5", "C reactive protein [Mass/volume] in Serum or Plasma", "mg/L", "< 5.0 mg/L", ("crp", "c-reactive protein", "c reactive protein")),
    ("1558-6", "Fasting glucose [Mass/volume] in Serum or Plasma", "mg/dL", "70-99 mg/dL", ("fbs", "fasting blood sugar", "fasting glucose", "खाली पेट शुगर")),
    ("2345-7", "Glucose [Mass/volume] in Serum or Plasma", "mg/dL", "70-140 mg/dL", ("rbs", "blood glucose", "random blood sugar", "blood sugar")),
    ("1521-4", "Glucose [Mass/volume] in Serum or Plasma 2 hours post meal", "mg/dL", "< 140 mg/dL", ("ppbs", "postprandial blood sugar")),
    ("2951-2", "Sodium [Moles/volume] in Serum or Plasma", "mmol/L", "135-145 mmol/L", ("sodium", "serum sodium", "na+", "सोडियम", "ಸೋಡಿಯಂ")),
    ("2823-3", "Potassium [Moles/volume] in Serum or Plasma", "mmol/L", "3.5-5.1 mmol/L", ("potassium", "serum potassium", "k+", "पोटैशियम", "ಪೊಟ್ಯಾಸಿಯಂ")),
    ("2075-0", "Chloride [Moles/volume] in Serum or Plasma", "mmol/L", "98-107 mmol/L", ("chloride", "serum chloride")),
    ("3094-0", "Urea nitrogen [Mass/volume] in Serum or Plasma", "mg/dL", "7-20 mg/dL", ("bun", "blood urea", "urea nitrogen")),
    ("3084-1", "Urate [Mass/volume] in Serum or Plasma", "mg/dL", "3.5-7.2 mg/dL", ("uric acid", "serum uric acid")),
    ("17861-6", "Calcium [Mass/volume] in Serum or Plasma", "mg/dL", "8.5-10.5 mg/dL", ("serum calcium", "calcium")),
    ("1975-2", "Bilirubin.total [Mass/volume] in Serum or Plasma", "mg/dL", "0.2-1.2 mg/dL", ("total bilirubin", "bilirubin", "बिलिरुबिन")),
    ("1968-7", "Bilirubin.direct [Mass/volume] in Serum or Plasma", "mg/dL", "0.0-0.3 mg/dL", ("direct bilirubin", "conjugated bilirubin")),
    ("1920-8", "Aspartate aminotransferase [Enzymatic activity/volume] in Serum", "U/L", "10-40 U/L", ("sgot", "aspartate aminotransferase")),
    ("1742-6", "Alanine aminotransferase [Enzymatic activity/volume] in Serum", "U/L", "7-56 U/L", ("sgpt", "alanine aminotransferase")),
    ("6768-6", "Alkaline phosphatase [Enzymatic activity/volume] in Serum", "U/L", "44-147 U/L", ("alkaline phosphatase", "alp")),
    ("1751-7", "Albumin [Mass/volume] in Serum or Plasma", "g/dL", "3.5-5.0 g/dL", ("serum albumin", "albumin")),
    ("2093-3", "Cholesterol [Mass/volume] in Serum or Plasma", "mg/dL", "< 200 mg/dL", ("total cholesterol", "cholesterol")),
    ("13457-7", "Cholesterol in LDL [Mass/volume] in Serum or Plasma", "mg/dL", "< 100 mg/dL", ("ldl", "ldl cholesterol")),
    ("2085-9", "Cholesterol in HDL [Mass/volume] in Serum or Plasma", "mg/dL", ">= 40 mg/dL", ("hdl", "hdl cholesterol")),
    ("2571-8", "Triglyceride [Mass/volume] in Serum or Plasma", "mg/dL", "< 150 mg/dL", ("triglycerides", "triglyceride")),
    ("3016-3", "Thyrotropin [Units/volume] in Serum or Plasma", "mIU/L", "0.4-4.0 mIU/L", ("tsh", "thyroid stimulating hormone")),
    ("10839-9", "Troponin I.cardiac [Mass/volume] in Serum or Plasma", "ng/mL", "< 0.04 ng/mL", ("troponin", "troponin i", "troponin-i")),
    ("6301-6", "INR in Platelet poor plasma by Coagulation assay", "{INR}", "0.8-1.2", ("inr", "pt/inr", "prothrombin time")),
    ("48065-7", "Fibrin D-dimer FEU [Mass/volume] in Platelet poor plasma", "ng/mL", "< 500 ng/mL", ("d-dimer", "d dimer")),
    ("2276-4", "Ferritin [Mass/volume] in Serum or Plasma", "ng/mL", "15-300 ng/mL", ("ferritin", "serum ferritin")),
    ("33959-8", "Procalcitonin [Mass/volume] in Serum or Plasma", "ng/mL", "< 0.5 ng/mL", ("procalcitonin",)),
    ("1989-3", "25-hydroxyvitamin D3 [Mass/volume] in Serum or Plasma", "ng/mL", "30-100 ng/mL", ("vitamin d", "25-oh vitamin d")),
)

for _loinc, _disp, _unit, _ref, _terms in _LAB_CATALOG:
    _meta = {
        "loinc": _loinc,
        "display": _disp,
        "unit": _unit,
        "reference_range": _ref,
    }
    for _t in _terms:
        LAB_LOINC_ONTOLOGY[_t] = dict(_meta)

# Offline ICMR NLEM / WHO Essential Drugs Ontology (RxNorm + WHO ATC + unitless names)
DRUG_RXNORM_ONTOLOGY: dict[str, dict[str, str]] = {}

_DRUG_CATALOG: tuple[tuple[str, str, str, str, str, tuple[str, ...]], ...] = (
    # Analgesics / Antipyretics / Anti-inflammatories
    ("161", "N02BE01", "Acetaminophen / Paracetamol", "paracetamol", "true", ("paracetamol", "acetaminophen", "dolo", "crocin", "calpol")),
    ("5640", "M01AE01", "Ibuprofen", "ibuprofen", "true", ("ibuprofen",)),
    ("3355", "M01AB05", "Diclofenac", "diclofenac", "true", ("diclofenac",)),
    ("1191", "N02BA01", "Aspirin", "aspirin", "true", ("aspirin", "ecosprin")),
    ("10689", "N02AX02", "Tramadol", "tramadol", "true", ("tramadol",)),
    # Antibiotics & Anti-TB (NTEP) & Antimalarials (NVBDCP)
    ("18631", "J01FA10", "Azithromycin", "azithromycin", "true", ("azithromycin",)),
    ("25037", "J01DD08", "Cefixime", "cefixime", "true", ("cefixime",)),
    ("723", "J01CA04", "Amoxicillin", "amoxicillin", "true", ("amoxicillin", "amoxycillin")),
    ("19711", "J01CR02", "Amoxicillin-Clavulanate", "amoxicillin-clavulanate", "true", ("amoxicillin-clavulanate", "clavulanate", "augmentin")),
    ("2193", "J01DD04", "Ceftriaxone", "ceftriaxone", "true", ("ceftriaxone",)),
    ("2194", "J01DC02", "Cefuroxime", "cefuroxime", "true", ("cefuroxime",)),
    ("2551", "J01MA02", "Ciprofloxacin", "ciprofloxacin", "true", ("ciprofloxacin",)),
    ("82122", "J01MA12", "Levofloxacin", "levofloxacin", "true", ("levofloxacin",)),
    ("7623", "J01MA01", "Ofloxacin", "ofloxacin", "true", ("ofloxacin",)),
    ("6922", "J01XD01", "Metronidazole", "metronidazole", "true", ("metronidazole",)),
    ("3640", "J01AA02", "Doxycycline", "doxycycline", "true", ("doxycycline",)),
    ("29561", "J01DH02", "Meropenem", "meropenem", "true", ("meropenem",)),
    ("8339", "J01CR05", "Piperacillin-Tazobactam", "piperacillin-tazobactam", "true", ("piperacillin", "tazobactam")),
    ("11124", "J01XA01", "Vancomycin", "vancomycin", "true", ("vancomycin",)),
    ("190376", "J01XX08", "Linezolid", "linezolid", "true", ("linezolid",)),
    ("10831", "J01EE01", "Cotrimoxazole", "cotrimoxazole", "true", ("cotrimoxazole", "sulfamethoxazole")),
    ("9384", "J04AB02", "Rifampin / Rifampicin", "rifampicin", "true", ("rifampicin", "rifampin")),
    ("6038", "J04AC01", "Isoniazid", "isoniazid", "true", ("isoniazid",)),
    ("4124", "J04AK02", "Ethambutol", "ethambutol", "true", ("ethambutol",)),
    ("8987", "J04AK01", "Pyrazinamide", "pyrazinamide", "true", ("pyrazinamide",)),
    ("115098", "P01BE03", "Artesunate", "artesunate", "true", ("artesunate",)),
    ("48937", "P01BF01", "Artemether-Lumefantrine", "artemether-lumefantrine", "true", ("artemether", "lumefantrine")),
    ("2393", "P01BA01", "Chloroquine", "chloroquine", "true", ("chloroquine",)),
    ("8686", "P01BA03", "Primaquine", "primaquine", "true", ("primaquine",)),
    ("430", "P02CA03", "Albendazole", "albendazole", "true", ("albendazole",)),
    ("13007", "P02CF01", "Ivermectin", "ivermectin", "true", ("ivermectin",)),
    ("4450", "J02AC01", "Fluconazole", "fluconazole", "true", ("fluconazole",)),
    ("281", "J05AB01", "Acyclovir", "acyclovir", "true", ("acyclovir", "aciclovir")),
    # Endocrine & Diabetes
    ("6809", "A10BA02", "Metformin", "metformin", "true", ("metformin",)),
    ("5856", "A10AB01", "Insulin", "insulin", "true", ("insulin", "glargine", "lispro", "aspart")),
    ("25789", "A10BB12", "Glimepiride", "glimepiride", "true", ("glimepiride",)),
    ("4821", "A10BB07", "Glipizide", "glipizide", "false", ("glipizide",)),
    ("593411", "A10BH01", "Sitagliptin", "sitagliptin", "false", ("sitagliptin",)),
    ("1545653", "A10BK03", "Empagliflozin", "empagliflozin", "false", ("empagliflozin",)),
    ("1488564", "A10BK01", "Dapagliflozin", "dapagliflozin", "false", ("dapagliflozin",)),
    ("10582", "H03AA01", "Levothyroxine", "levothyroxine", "true", ("levothyroxine", "thyroxine")),
    # Cardiovascular & Antithrombotics
    ("17767", "C08CA01", "Amlodipine", "amlodipine", "true", ("amlodipine",)),
    ("73494", "C09CA07", "Telmisartan", "telmisartan", "true", ("telmisartan",)),
    ("52175", "C09CA01", "Losartan", "losartan", "true", ("losartan",)),
    ("3827", "C09AA02", "Enalapril", "enalapril", "true", ("enalapril",)),
    ("35296", "C09AA05", "Ramipril", "ramipril", "true", ("ramipril",)),
    ("1202", "C07AB03", "Atenolol", "atenolol", "true", ("atenolol",)),
    ("6918", "C07AB02", "Metoprolol", "metoprolol", "true", ("metoprolol",)),
    ("4603", "C03CA01", "Furosemide", "furosemide", "true", ("furosemide", "frusemide")),
    ("9997", "C03DA01", "Spironolactone", "spironolactone", "true", ("spironolactone",)),
    ("83367", "C10AA05", "Atorvastatin", "atorvastatin", "true", ("atorvastatin",)),
    ("301542", "C10AA07", "Rosuvastatin", "rosuvastatin", "false", ("rosuvastatin",)),
    ("32968", "B01AC04", "Clopidogrel", "clopidogrel", "true", ("clopidogrel",)),
    ("5224", "B01AB01", "Heparin", "heparin", "true", ("heparin",)),
    ("67108", "B01AB05", "Enoxaparin", "enoxaparin", "true", ("enoxaparin",)),
    ("11289", "B01AA03", "Warfarin", "warfarin", "true", ("warfarin",)),
    ("3407", "C01AA05", "Digoxin", "digoxin", "true", ("digoxin",)),
    ("703", "C01BD01", "Amiodarone", "amiodarone", "true", ("amiodarone",)),
    ("4917", "C01DA02", "Nitroglycerin", "nitroglycerin", "true", ("nitroglycerin", "sorbitrate", "isosorbide")),
    # Respiratory, Steroids, GI, Neuro/Psychiatry, Maternal/Heme/Oncology
    ("435", "R03AC02", "Salbutamol", "salbutamol", "true", ("salbutamol", "levosalbutamol")),
    ("19831", "R03BA02", "Budesonide", "budesonide", "true", ("budesonide",)),
    ("88249", "R03DC03", "Montelukast", "montelukast", "false", ("montelukast",)),
    ("8640", "H02AB06", "Prednisolone", "prednisolone", "true", ("prednisolone",)),
    ("3264", "H02AB02", "Dexamethasone", "dexamethasone", "true", ("dexamethasone",)),
    ("5492", "H02AB09", "Hydrocortisone", "hydrocortisone", "true", ("hydrocortisone",)),
    ("40790", "A02BC02", "Pantoprazole", "pantoprazole", "true", ("pantoprazole",)),
    ("7646", "A02BC01", "Omeprazole", "omeprazole", "true", ("omeprazole",)),
    ("26225", "A04AA01", "Ondansetron", "ondansetron", "true", ("ondansetron",)),
    ("3628", "A03FA03", "Domperidone", "domperidone", "true", ("domperidone",)),
    ("20610", "R06AE07", "Cetirizine", "cetirizine", "true", ("cetirizine", "levocetirizine")),
    ("8183", "N03AB02", "Phenytoin", "phenytoin", "true", ("phenytoin",)),
    ("2002", "N03AF01", "Carbamazepine", "carbamazepine", "true", ("carbamazepine",)),
    ("114477", "N03AX14", "Levetiracetam", "levetiracetam", "true", ("levetiracetam",)),
    ("321988", "N06AB10", "Escitalopram", "escitalopram", "true", ("escitalopram",)),
    ("36437", "N06AB06", "Sertraline", "sertraline", "false", ("sertraline",)),
    ("5552", "L01XX05", "Hydroxyurea", "hydroxyurea", "true", ("hydroxyurea",)),
    ("7804", "H01BB02", "Oxytocin", "oxytocin", "true", ("oxytocin",)),
    ("6585", "B05XA05", "Magnesium sulfate", "magnesium sulfate", "true", ("magnesium sulfate",)),
    ("4511", "B03BB01", "Folic acid", "folic acid", "true", ("folic acid",)),
    ("4337", "B03AA07", "Ferrous sulfate", "ferrous sulfate", "true", ("ferrous sulfate",)),
)

for _rxnorm, _atc, _disp, _unitless, _nlem, _terms in _DRUG_CATALOG:
    _meta = {
        "rxnorm": _rxnorm,
        "atc": _atc,
        "display": _disp,
        "unitless_name": _unitless,
        "nlem": _nlem,
    }
    for _t in _terms:
        DRUG_RXNORM_ONTOLOGY[_t] = dict(_meta)

_ICD_CODE_RE = re.compile(r"\b([A-TV-Z]\d{2}(?:\.\d{1,2})?)\b")

_MATCHER_LOCK = threading.Lock()
_MATCHERS_CACHE: dict[str, Any] | None = None
_INDIC_NOISE_TRANS = str.maketrans("", "", "\u093c\u200c\u200d")


def _normalize_indic_match_text(text: str) -> str:
    """Strip Devanagari nukta and ZWJ/ZWNJ joiners for robust Indic ontology matching."""
    return text.translate(_INDIC_NOISE_TRANS)


def _compile_table_matchers(table: dict[str, dict[str, str]]) -> dict[str, Any]:
    ascii_terms: list[str] = []
    dev_terms: list[str] = []
    kn_terms: list[str] = []
    ascii_lookup: dict[str, dict[str, str]] = {}
    dev_lookup: dict[str, dict[str, str]] = {}
    kn_lookup: dict[str, dict[str, str]] = {}

    for term, meta in table.items():
        if term.isascii():
            low = term.casefold()
            ascii_terms.append(low)
            ascii_lookup[low] = meta
        elif any("\u0c80" <= ch <= "\u0cff" for ch in term):
            norm_t = _normalize_indic_match_text(term)
            kn_terms.append(norm_t)
            kn_lookup[norm_t] = meta
        else:
            norm_t = _normalize_indic_match_text(term)
            dev_terms.append(norm_t)
            dev_lookup[norm_t] = meta

    ascii_terms = sorted(set(ascii_terms), key=len, reverse=True)
    dev_terms = sorted(set(dev_terms), key=len, reverse=True)
    kn_terms = sorted(set(kn_terms), key=len, reverse=True)

    return {
        "ascii_re": (
            re.compile(r"(?i)(?<![A-Za-z0-9])(?:" + "|".join(re.escape(t) for t in ascii_terms) + r")(?![A-Za-z0-9])")
            if ascii_terms
            else None
        ),
        "dev_re": (
            re.compile(r"(?<![\u0900-\u097f])(?:" + "|".join(re.escape(t) for t in dev_terms) + r")(?![\u0900-\u097f])")
            if dev_terms
            else None
        ),
        "kn_re": (
            re.compile(
                r"(?<![\u0c80-\u0cff])(?:"
                + "|".join(re.escape(t) for t in kn_terms)
                + r")(?=(?:[^\u0c80-\u0cff]|ಗೆ|ಕ್ಕೆ|ಇಂದ|ದಿಂದ|ನಿಂದ|ಯಲ್ಲಿ|ದಲ್ಲಿ|ಅಲ್ಲಿ|$))"
            )
            if kn_terms
            else None
        ),
        "ascii_lookup": ascii_lookup,
        "dev_lookup": dev_lookup,
        "kn_lookup": kn_lookup,
    }


def _get_ontology_matchers() -> dict[str, dict[str, Any]]:
    global _MATCHERS_CACHE
    if _MATCHERS_CACHE is not None:
        return _MATCHERS_CACHE
    with _MATCHER_LOCK:
        if _MATCHERS_CACHE is not None:
            return _MATCHERS_CACHE
        _MATCHERS_CACHE = {
            "conditions": _compile_table_matchers(CONDITION_ONTOLOGY),
            "labs": _compile_table_matchers(LAB_LOINC_ONTOLOGY),
            "drugs": _compile_table_matchers(DRUG_RXNORM_ONTOLOGY),
        }
        return _MATCHERS_CACHE


def _find_table_matches(text: str, matcher_bundle: dict[str, Any]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    ascii_re = matcher_bundle["ascii_re"]
    if ascii_re is not None:
        lookup = matcher_bundle["ascii_lookup"]
        for m in ascii_re.finditer(text):
            meta = lookup.get(m.group(0).casefold())
            if meta is not None:
                found.append(meta)
    dev_re = matcher_bundle["dev_re"]
    kn_re = matcher_bundle["kn_re"]
    norm_indic = _normalize_indic_match_text(text) if (dev_re is not None or kn_re is not None) else text
    if dev_re is not None:
        lookup = matcher_bundle["dev_lookup"]
        for m in dev_re.finditer(norm_indic):
            meta = lookup.get(m.group(0))
            if meta is not None:
                found.append(meta)
    if kn_re is not None:
        lookup = matcher_bundle["kn_lookup"]
        for m in kn_re.finditer(norm_indic):
            meta = lookup.get(m.group(0))
            if meta is not None:
                found.append(meta)
    return found


def get_ontology_coverage_stats() -> dict[str, int]:
    """Return offline canonical entry counts across ICD-10, LOINC, and ICMR NLEM/RxNorm/ATC."""
    unique_icd = {v["icd10"] for v in CONDITION_ONTOLOGY.values()}
    unique_loinc = {v["loinc"] for v in LAB_LOINC_ONTOLOGY.values()}
    unique_rx = {v["rxnorm"] for v in DRUG_RXNORM_ONTOLOGY.values()}
    return {
        "unique_icd10_conditions": len(unique_icd),
        "unique_loinc_labs": len(unique_loinc),
        "unique_nlem_drugs": len(unique_rx),
        "total_canonical_entries": len(unique_icd) + len(unique_loinc) + len(unique_rx),
        "total_synonym_keys": len(CONDITION_ONTOLOGY) + len(LAB_LOINC_ONTOLOGY) + len(DRUG_RXNORM_ONTOLOGY),
    }


def normalize_clinical_concepts(text: str) -> dict[str, Any]:
    """Extract and normalize offline ICD-10, SNOMED-CT, LOINC, and RxNorm/ATC codes from trilingual text."""
    if not text or not text.strip():
        return {
            "conditions": [],
            "labs": [],
            "medications": [],
            "rare_disease_present": False,
        }

    matchers = _get_ontology_matchers()
    conditions: list[dict[str, Any]] = []
    seen_icd: set[str] = set()
    for meta in _find_table_matches(text, matchers["conditions"]):
        if meta["icd10"] not in seen_icd:
            seen_icd.add(meta["icd10"])
            conditions.append(
                {
                    "icd10": meta["icd10"],
                    "snomed_ct": meta["snomed"],
                    "display": meta["display"],
                    "is_rare_disease": meta["rare"] == "true",
                    "category": meta.get("category", "general"),
                }
            )
    for m in _ICD_CODE_RE.finditer(text):
        code = m.group(1)
        if code == "B12":
            prefix = text[max(0, m.start() - 12) : m.start()].casefold()
            if "vitamin" in prefix or "vit" in prefix:
                continue
        if code not in seen_icd:
            seen_icd.add(code)
            conditions.append(
                {
                    "icd10": code,
                    "snomed_ct": "",
                    "display": f"ICD-10 {code}",
                    "is_rare_disease": False,
                    "category": "icd10_direct",
                }
            )

    labs: list[dict[str, str]] = []
    seen_loinc: set[str] = set()
    for meta in _find_table_matches(text, matchers["labs"]):
        if meta["loinc"] not in seen_loinc:
            seen_loinc.add(meta["loinc"])
            labs.append(dict(meta))

    drugs: list[dict[str, str]] = []
    seen_rx: set[str] = set()
    for meta in _find_table_matches(text, matchers["drugs"]):
        if meta["rxnorm"] not in seen_rx:
            seen_rx.add(meta["rxnorm"])
            drugs.append(dict(meta))

    return {
        "conditions": conditions,
        "labs": labs,
        "medications": drugs,
        "rare_disease_present": any(c["is_rare_disease"] for c in conditions),
    }


def shift_ist_timestamps_preserving_intervals(
    timestamps_iso: list[str],
    shift_days: int,
) -> dict[str, Any]:
    """Shift a patient's clinical timestamps in IST (+05:30) while provably preserving exact deltas."""
    parsed: list[dt.datetime] = []
    for raw in timestamps_iso:
        s = raw.strip().replace("Z", "+00:00")
        if len(s) == 10:
            s = s + "T09:00:00+05:30"
        d = dt.datetime.fromisoformat(s)
        if d.tzinfo is None:
            d = d.replace(tzinfo=IST)
        else:
            d = d.astimezone(IST)
        parsed.append(d)

    delta = dt.timedelta(days=int(shift_days))
    shifted = [d + delta for d in parsed]

    raw_intervals_hr = [
        round((parsed[i + 1] - parsed[i]).total_seconds() / 3600.0, 4)
        for i in range(len(parsed) - 1)
    ]
    shifted_intervals_hr = [
        round((shifted[i + 1] - shifted[i]).total_seconds() / 3600.0, 4)
        for i in range(len(shifted) - 1)
    ]
    return {
        "timezone": "IST (+05:30)",
        "shift_days": int(shift_days),
        "shifted_timestamps_ist": [d.isoformat() for d in shifted],
        "intervals_hours": shifted_intervals_hr,
        "intervals_preserved_exact": raw_intervals_hr == shifted_intervals_hr,
    }
