# 🎓 Təhsil Göstəricilərinin Təhlili və Tələbə Uğurunun Proqnozlaşdırılması

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Hazır-2ea44f?style=flat)

**DataRace Datathon** (Azərbaycan Respublikası Elm və Təhsil Nazirliyi & Milli Süni İntellekt Mərkəzi) hazırlığı çərçivəsində hazırlanmış tam (end-to-end) Data Analitika və Machine Learning layihəsi. 

Layihənin əsas məqsədi şagird və tələbələrin dərsə davamiyyətini, əvvəlki imtahan nəticələrini və rəqəmsal resurslardan istifadə aktivliyini təhlil edərək imtahandan kəsilmə riskini erkən mərhələdə aşkarlamaqdır.

---

## 📌 Layihənin Məqsədi və Həll Yolu

* **Problemin Təyini:** Akademik geriləmə və kəsilmə riski olan tələbələri gecikmədən müəyyən etmək.
* **Data Analizi (EDA):** Regionlar, məktəb növləri və sosial faktorlar üzrə gizli asılılıqları üzə çıxarmaq.
* **Proqnozlaşdırma:** `Random Forest` klassifikasiya modeli ilə risk qrupunu yüksək dəqiqliklə təsnif etmək.

---

## 📂 Repozitoriya Strukturu

```text
student-success-prediction/
├── tehsil_analitika.py          # Dataset generasiyası, EDA, Feature Engineering və ML modeli
├── tehsil_datasi.csv            # 5,000 sətirlik sintetik təhsil məlumat bazası
├── regionlar_uzre_risk.png      # Regionlar üzrə kəsilmə riski faizinin vizual müqayisəsi
├── esas_faktorlar.png           # Modelin qərarlarına təsir edən əsas dəyişənlər
├── davamiyyet_bal_elaqesi.png   # Davamiyyət və orta balın risk statusu ilə paylanması
└── README.md                    # Layihə sənədləşdirilməsi
