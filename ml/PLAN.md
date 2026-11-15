# ECG 12-Lead Feature-Based Multi-Task Classification --- Implementation Plan

**Versi 1.0 --- Oktober 2026**

## Tujuan Dokumen

Mendefinisikan rencana implementasi end-to-end untuk klasifikasi ECG
berbasis ekstraksi fitur per lead dan machine learning. Dokumen mencakup
strategi dataset, harmonisasi label, preprocessing, feature engineering,
training, evaluasi, deployment, milestone, serta risiko implementasi.

## Arah Penelitian yang Disetujui Pemilik Project

Revisi yang disetujui pemilik project pada 4 November 2026 mengubah fokus
penelitian menjadi **ECG classification based on feature extraction and
machine learning**. Metode utama adalah XGBoost, LightGBM, dan Random
Forest. Deep learning/ResNet bukan metode utama. Bagian lama yang menyebut
ResNet sebagai baseline bersifat historis dan tidak mengarahkan eksperimen
saat ini.

M4 direvisi menjadi **Feature Dataset Preparation & Patient-Level Split**:
audit fitur RAW/F0/F1/F2, pembuatan matrix per kondisi sinyal, harmonisasi
label enam head dengan UNKNOWN tetap terpisah, serta split pasien yang
dapat dipakai ulang. Tidak ada training classifier dalam M4. Setiap
kondisi filter menjadi dataset eksperimen terpisah; fitur lintas kondisi
tidak digabung dalam satu matrix.

## Parameter Baseline

  Parameter      Rancangan baseline
  -------------- ----------------------------------------------
  Input          12-lead ECG; statistical + waveform feature vector
  Sampling       sumber distandardisasi ke 500 Hz / 10 detik
  Features       168 fitur numerik per kondisi pada matrix M4
  Model          XGBoost, LightGBM, Random Forest
  Split          Patient-level train / validation / test
  Metrik utama   Macro-F1 + per-class sensitivity/specificity

------------------------------------------------------------------------

## 1. Ringkasan Implementasi

Sistem dirancang sebagai model multi-task / multi-head untuk menghindari
pemaksaan seluruh diagnosis ECG ke dalam satu softmax. Satu shared ECG
encoder mengekstraksi representasi morfologi dan ritme, kemudian
representasi tersebut digunakan oleh enam head yang masing-masing
menangani kategori diagnosis yang lebih konsisten secara klinis.

### 1.1 Classification Heads

  -----------------------------------------------------------------------
  Head                    Kelas / Output          Aktivasi
  ----------------------- ----------------------- -----------------------
  1\. Rhythm              NSR, Sinus Tachycardia, 7-class Softmax
                          Sinus Bradycardia, SVT, 
                          VT, VFib, AFib          

  2\. PVC/VES             Absent, Present         Binary Sigmoid

  3\. PAC/SVES            Absent, Present         Binary Sigmoid

  4\. BBB                 None, RBBB, LBBB        3-class Softmax

  5\. AV Block            None, 1st Degree,       5-class Softmax
                          Mobitz I, Mobitz II,    
                          Complete AV Block       

  6\. ST Segment          No ST Elevation, ST     Binary Sigmoid
                          Elevation               
  -----------------------------------------------------------------------

> **Prinsip utama:** Mutual exclusivity berlaku di dalam head softmax,
> bukan di antara seluruh diagnosis. Contoh: satu ECG dapat memiliki
> predominant rhythm Sinus Bradycardia, RBBB, 1st-degree AV block, dan
> PVC secara bersamaan.

*Gambar 1 pada PDF: Arsitektur baseline multi-head ECG classifier.
Diagram visual tidak disertakan dalam konversi Markdown ini.*

## 2. Strategi Dataset

Strategi dataset menggunakan satu corpus utama yang paling dekat dengan
target label, kemudian menambahkan sumber data untuk kelas langka dan
validasi eksternal. Seluruh sumber dikonversi ke schema label internal
yang sama dan tidak dipaksa memiliki anotasi lengkap untuk setiap head.

### 2.1 Dataset yang Direncanakan

  ------------------------------------------------------------------------
  Dataset           Peran             Karakteristik     Catatan
                                      utama             implementasi
  ----------------- ----------------- ----------------- ------------------
  Shaoxing-Ningbo / Core training     45,152 subjek;    Mencakup SR, ST,
  Chapman           dataset           12-lead; 500 Hz;  SB, AFIB, SVT,
                                      label ahli \[1\]  APB, VPB, RBBB,
                                                        LBBB, 1AVB, 2AVB1,
                                                        2AVB2, 3AVB, STE
                                                        \[2\].

  Leipzig Heart     Rare-class        12-lead + anotasi Gunakan terutama
  Center            enrichment        expert; mencakup  untuk enrichment
                                      SVT dan VT \[3\]  VT/SVT; domain
                                                        pediatrik/CHD
                                                        perlu
                                                        diperhatikan.

  MIMIC-IV-ECG      Large-scale       \~800k ECG,       Gunakan
                    rare-case mining  \~160k pasien;    report-linked
                                      12-lead; 10 s;    mining untuk
                                      500 Hz \[4\]      kandidat VT/VFib;
                                                        validasi label
                                                        sebelum training.

  PTB-XL            Pretraining /     \~21.8k clinical  Baik untuk
                    external          12-lead ECG; 10   representational
                    validation        s; 100/500 Hz     pretraining dan
                                      \[5\]             uji generalisasi
                                                        lintas-dataset.
  ------------------------------------------------------------------------

### 2.2 Coverage Target Label

  -----------------------------------------------------------------------------------
  Target      Shaoxing     Leipzig     MIMIC-IV-ECG   PTB-XL          Rencana
  ----------- ------------ ----------- -------------- --------------- ---------------
  NSR / Sinus Ya           Sebagian    Dapat          Ya/tergantung   Core: Shaoxing
  Tachy /                              ditambang      mapping         
  Sinus Brady                                                         

  SVT         Ya           Ya          Dapat          Terbatas        Shaoxing +
                                       ditambang                      Leipzig

  VT          Tidak        Ya          Dapat          Terbatas        Leipzig + MIMIC
              eksplisit                ditambang                      
              pada                                                    
              vocabulary                                              
              utama                                                   

  VFib        Tidak        Tidak       Dapat          Sangat terbatas MIMIC + expert
                           sebagai     ditambang dari                 validation
                           fokus utama reports /                      
                                       clinical                       
                                       context                        

  AFib        Ya           Ya          Dapat          Ya              Shaoxing +
                                       ditambang                      external
                                                                      validation

  PVC/PAC     Ya (VPB/APB) Ya          Dapat          Ya              Shaoxing +
                                       ditambang                      cross-dataset

  RBBB/LBBB   Ya           Ya          Dapat          Ya              Shaoxing +
                                       ditambang                      PTB-XL

  AV Block I  Ya           Sebagian    Dapat          Sebagian        Shaoxing
  / Mobitz I                           ditambang                      sebagai sumber
  / Mobitz II                                                         utama
  / Complete                                                          

  ST          Ya (STE)     Bukan fokus Dapat          Ya/bervariasi   Shaoxing +
  Elevation                            ditambang                      PTB-XL/MIMIC
  -----------------------------------------------------------------------------------

*Gambar 2 pada PDF: Strategi penggabungan dataset. Diagram visual tidak
disertakan dalam konversi Markdown ini.*

> **Keputusan dataset:** Jangan mencampur dataset ECG 1-2 lead langsung
> ke model 12-lead hanya untuk menambah VFib. Prioritaskan 12-lead
> candidates dari MIMIC-IV-ECG agar dimensionalitas dan domain input
> tetap konsisten.

## 3. Harmonisasi Label dan Master Schema

Setiap record dikonversi ke metadata terstruktur. Label yang tidak
tersedia pada suatu dataset diberi nilai `UNKNOWN/-1` dan dikeluarkan
dari loss melalui masking. Pendekatan ini memungkinkan penggunaan
beberapa dataset tanpa membuat label negatif palsu.

### 3.1 Master Metadata Schema

  Field             Contoh                Keterangan
  ----------------- --------------------- --------------------------------------
  `record_id`       `SX_000001`           ID unik lintas dataset
  `patient_id`      `SX_P000001`          Dipakai untuk patient-level split
  `dataset`         `SHAOXING`            Sumber data
  `signal_path`     `.../000001.npy`      Path sinyal terstandardisasi
  `sampling_rate`   `500`                 Sampling setelah harmonisasi
  `rhythm`          `AFIB`                Salah satu kelas Rhythm atau UNKNOWN
  `pvc`             `1`                   0/1/-1
  `pac`             `0`                   0/1/-1
  `bbb`             `RBBB`                NONE/RBBB/LBBB/UNKNOWN
  `av_block`        `NONE`                5 kelas/UNKNOWN
  `st_elevation`    `0`                   0/1/-1
  `label_source`    `expert_annotation`   Sumber ground truth

### 3.2 Mapping Shaoxing-Ningbo

  Acronym sumber   Label internal
  ---------------- -------------------
  SR               NSR
  ST               SINUS_TACHYCARDIA
  SB               SINUS_BRADYCARDIA
  AFIB             AFIB
  SVT              SVT
  VPB              PVC_PRESENT
  APB              PAC_PRESENT
  RBBB             RBBB
  LBBB             LBBB
  1AVB             AV_BLOCK_1
  2AVB1            MOBITZ_I
  2AVB2            MOBITZ_II
  3AVB             COMPLETE_AV_BLOCK
  STE              ST_ELEVATION

> **Aturan labeling:** Label absent hanya boleh diberikan jika dataset
> memang memiliki anotasi yang cukup untuk menyatakan tidak adanya
> kondisi. Jika sebuah dataset tidak mengannotasi PVC/PAC, jangan
> mengubah missing annotation menjadi Absent; gunakan UNKNOWN dan mask
> loss.

## 4. Pipeline Data dan Preprocessing

1.  Lakukan data audit: format file, lead order, sampling rate, durasi,
    units, missing lead, clipping, dan corrupt record.
2.  Standardisasi lead order menjadi `I, II, III, aVR, aVL, aVF, V1-V6`.
3.  Resample seluruh data ke 500 Hz untuk baseline agar konsisten dengan
    Shaoxing dan MIMIC-IV-ECG.
4.  Gunakan fixed 10-second window. Record lebih panjang dipotong dengan
    aturan yang terdokumentasi; record lebih pendek ditolak atau dipad
    dengan sangat hati-hati.
5.  Filtering baseline: high-pass untuk baseline wander dan low-pass
    untuk high-frequency noise; hindari filtering agresif yang dapat
    merusak ST morphology.
6.  Normalisasi amplitudo per lead menggunakan statistik training set
    atau per-record normalization yang diuji terhadap ST-segment
    preservation.
7.  Quality gate sebelum training: missing lead, saturation, near-flat
    line, extreme noise, dan amplitude anomalies.
8.  Simpan preprocessing config dan checksum agar eksperimen
    reproducible.

### 4.1 Split Data

Gunakan **patient-level split**, bukan segment-level split. Satu pasien
tidak boleh muncul pada train dan validation/test secara bersamaan.
Untuk evaluasi final, pertahankan minimal satu external dataset yang
tidak pernah digunakan untuk fitting threshold atau hyperparameter.

## 5. Feature-Based Model and Training Plan

### 5.1 Primary Algorithms

The primary estimators are XGBoost, LightGBM, and Random Forest. Each
filter condition (RAW, F0, F1, F2) is a separate experiment with its own
feature matrix. The M4 schema defines 168 numeric columns: per-lead
amplitude statistics and valid waveform summaries. Status strings and
variable-length intervals remain in sidecars, not in the model feature
matrix. The current filtered matrices are pilot-only and are not suitable
for model training.

### 5.2 Six Targets and UNKNOWN Masking

Train one estimator per classification head unless a later methodology
decision approves another formulation. Categorical heads use their
documented class indices; binary heads use 0/1. Remove `UNKNOWN=-1` rows
for that head's fit and metric calculation; never recode UNKNOWN as
negative. Preserve record/patient metadata outside the predictor matrix.

### 5.3 Missing Features and Imbalance

Do not replace missing detections with zero. XGBoost/LightGBM may use
missing-value handling; Random Forest compatibility depends on the chosen
library version. If imputation is needed, fit it on train only and apply
the frozen transform to validation/test. Evaluate class weighting or
sampling from train-label distribution and report the effective class
counts. Do not augment raw ECG in a feature-only experiment unless a
separate approved feature-space method is documented.

### 5.4 Controlled Comparison

Use the same patient split and target-specific known-label rows across
algorithm comparisons within a filter condition. Keep RAW/F0/F1/F2
features separate. Select hyperparameters and any binary threshold using
validation only; open test only after the pipeline and selection rule are
frozen. Report per-head, per-class, and per-dataset metrics and retain
unsupported classes as unsupported rather than manufacturing labels.

## 6. Evaluasi dan Kriteria Keberhasilan

### 6.1 Metrik Minimum

  -----------------------------------------------------------------------
  Head                    Metrik minimum          Catatan
  ----------------------- ----------------------- -----------------------
  Rhythm                  Macro-F1, per-class     Jangan menjadikan
                          sensitivity,            accuracy sebagai metrik
                          specificity, confusion  utama.
                          matrix, AUROC           

  PVC / PAC               F1, sensitivity,        AUPRC penting untuk
                          specificity, AUROC,     kelas langka.
                          AUPRC                   

  BBB                     Macro-F1, per-class     Evaluasi RBBB dan LBBB
                          recall, confusion       terpisah.
                          matrix                  

  AV Block                Macro-F1, per-class     Laporan terpisah untuk
                          recall, confusion       Mobitz I/II dan
                          matrix                  complete block.

  ST Elevation            Sensitivity,            Pilih threshold dari
                          specificity, F1,        validation set, bukan
                          AUROC/AUPRC             test set.
  -----------------------------------------------------------------------

### 6.2 Threshold dan Confidence

-   Binary head tidak wajib memakai threshold 0.5; cari threshold dari
    validation set sesuai objective (mis. F1 maksimum atau target
    sensitivity).
-   Untuk softmax head, tambahkan confidence gate: jika max probability
    di bawah threshold, keluarkan `Uncertain/Unclassified` pada
    deployment.
-   Lakukan probability calibration (temperature scaling atau metode
    lain) jika confidence dipakai untuk decision support.
-   Laporkan performance per dataset, bukan hanya pooled metric, untuk
    melihat domain shift.

### 6.3 External Validation

PTB-XL atau dataset lain yang tidak digunakan saat fitting digunakan
sebagai external test untuk menilai generalisasi. Untuk kelas yang tidak
tersedia pada external dataset, evaluasi hanya head/kelas yang memiliki
ground truth yang kompatibel.

## 7. Milestone Implementasi

  ------------------------------------------------------------------------
  Milestone               Deliverable             Definition of Done
  ----------------------- ----------------------- ------------------------
  M1 - Data Audit         Dataset inventory +     Seluruh sumber,
                          access checklist        lisensi/access, format,
                                                  dan label coverage
                                                  terdokumentasi.

  M2 - Label              Master metadata +       Satu schema; UNKNOWN
  Harmonization           mapping scripts         handling; mapping
                                                  unit-tested.

  M3 - Preprocessing      Reproducible            Output 12 × 5000; QC
                          preprocessing pipeline  report; no lead-order
                                                  ambiguity.

  M4 - Feature Dataset    RAW/F0/F1/F2 matrices,  Record/patient
       Preparation &      schema, missingness,   provenance retained;
       Patient Split      labels, reusable split no leakage; UNKNOWN
                                                  preserved; no training.

  M5 - Classical ML       XGBoost, LightGBM,      Train-only imputation /
       Training           Random Forest          scaling where needed;
                                                  patient split reused.

  M6 - Evaluation         Evaluation report       Per-head metrics,
                                                  confusion matrices,
                                                  thresholds, error
                                                  analysis.

  M7 - Deployment         Inference package/API   Structured output +
                                                  confidence +
                                                  model/version metadata.

  M8 - Validation         Final model card +      External validation,
                          limitations             known failure modes,
                                                  dataset provenance.
  ------------------------------------------------------------------------

*Gambar 3 pada PDF: Milestone implementasi yang direkomendasikan.
Diagram visual tidak disertakan dalam konversi Markdown ini.*

## 8. Struktur Repository dan Deployment

Struktur repository harus memisahkan data preparation, model definition,
training, evaluation, dan inference agar eksperimen dapat direproduksi
dan deployment tidak membawa dependency training yang tidak diperlukan.

``` text
ecg-classifier/
├── configs/
│   ├── data.yaml
│   ├── model.yaml
│   └── training.yaml
├── datasets/
│   ├── loaders.py
│   ├── preprocessing.py
│   ├── quality.py
│   └── label_mapping.py
├── models/
│   ├── encoder.py
│   ├── heads.py
│   └── multihead_ecg.py
├── training/
│   ├── losses.py
│   ├── trainer.py
│   └── metrics.py
├── evaluation/
│   ├── evaluate.py
│   ├── calibration.py
│   └── error_analysis.py
├── inference/
│   ├── predictor.py
│   └── postprocessing.py
└── tests/
```

### 8.1 Structured Inference Output

Output inference sebaiknya menyimpan class, probability/confidence,
threshold version, preprocessing version, dan model version.

Contoh:

``` json
{
  "rhythm": {"class": "AFIB", "confidence": 0.94},
  "pvc": {"present": true, "confidence": 0.81},
  "pac": {"present": false, "confidence": 0.92},
  "bbb": {"class": "RBBB", "confidence": 0.88},
  "av_block": {"class": "NONE", "confidence": 0.91},
  "st_elevation": {"present": false, "confidence": 0.89},
  "model_version": "ecg-mh-v1.0"
}
```

## 9. Risiko Utama dan Mitigasi

  -----------------------------------------------------------------------------
  Risiko                  Dampak                    Mitigasi
  ----------------------- ------------------------- ---------------------------
  Rare VT/VFib            Model dapat bias ke kelas Targeted mining MIMIC,
                          umum                      Leipzig enrichment, expert
                                                    validation, AUPRC
                                                    reporting.

  Dataset label mismatch  False negatives dari      UNKNOWN mask, source-aware
                          missing annotation        mapping, audit label
                                                    semantics.

  Domain shift antar      Performance turun pada    External validation,
  rumah sakit/perangkat   external data             normalization audit,
                                                    dataset-wise metrics.

  Preprocessing merusak   False ST                  Filter conservative,
  ST                      elevation/normalization   raw-vs-filtered visual QC,
                                                    ablation study.

  Patient leakage         Metrik terlalu optimistis Patient-level split dan
                                                    deduplication.

  Co-occurring diagnoses  Single-label formulation  Multi-head design dan
                          kehilangan informasi      per-head targets.

  Confidence tidak        Prediksi terlalu yakin    Validation calibration +
  terkalibrasi                                      Uncertain output.

  Clinical deployment     Output disalahartikan     Gunakan sebagai
  risk                    sebagai diagnosis final   decision-support/research
                                                    output dan dokumentasikan
                                                    limitations.
  -----------------------------------------------------------------------------

## 10. Acceptance Criteria Model v1

-   Input pipeline konsisten untuk seluruh dataset: lead order, unit,
    sampling rate, dan window telah tervalidasi.
-   Tidak ada patient leakage antara train, validation, dan test.
-   Missing-label masking diuji dengan unit test dan manual batch
    inspection.
-   Semua enam heads dapat dilatih end-to-end dan menghasilkan output
    terstruktur.
-   Performance dilaporkan per head, per class, dan per dataset; bukan
    hanya overall accuracy.
-   Threshold binary head ditetapkan dari validation set dan dibekukan
    sebelum final test.
-   External validation dijalankan minimal pada satu dataset yang tidak
    digunakan untuk tuning.
-   Model card mencantumkan sumber dataset, limitations, known failure
    modes, dan intended use.

> **Prioritas v1:** Utamakan correctness pipeline, label semantics, no
> leakage, dan reproducibility. Optimasi arsitektur (Transformer,
> self-supervised pretraining, ensemble) baru dilakukan setelah baseline
> memiliki evaluasi yang dapat dipercaya.

## Referensi Dataset

\[1\] Zheng, J. et al. *A large scale 12-lead electrocardiogram database
for arrhythmia study.* PhysioNet v1.0.0. Dataset berisi ECG 12-lead dari
45,152 pasien pada 500 Hz.\
https://physionet.org/content/ecg-arrhythmia/1.0.0/

\[2\] PhysioNet. `ConditionNames_SNOMED-CT.csv` untuk Shaoxing-Ningbo
database; mencantumkan 1AVB, 2AVB1, 2AVB2, 3AVB, APB, VPB, RBBB, LBBB,
SB, SR, AFIB, ST, SVT, STE, dan label lain.\
https://physionet.org/content/ecg-arrhythmia/1.0.0/ConditionNames_SNOMED-CT.csv

\[3\] *Leipzig Heart Center ECG-Database: Arrhythmias in Children and
Patients with Congenital Heart Disease v1.0.0.* PhysioNet. Memuat
12-lead ECG dengan anotasi expert termasuk SVT dan VT.\
https://physionet.org/content/leipzig-heart-center-ecg/1.0.0/

\[4\] Gow, B. et al. *MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched
Subset v1.0.* PhysioNet. Sekitar 800,000 ECG, hampir 160,000 pasien,
12-lead, 10 detik, 500 Hz. DOI: 10.13026/4nqg-sb35.

\[5\] Wagner, P. et al. *PTB-XL, a large publicly available
electrocardiography dataset.* PhysioNet. Clinical 12-lead ECG, 10 detik,
tersedia pada 100 dan 500 Hz.\
https://physionet.org/content/ptb-xl/

------------------------------------------------------------------------

*Dokumen ini merupakan implementation plan teknis untuk pengembangan dan
evaluasi model.*
