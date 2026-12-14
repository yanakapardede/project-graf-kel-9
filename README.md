# Prediksi Kesiapan Latihan Atlet Sepak Bola Menggunakan Heterogeneous Graph Neural Network

## Deskripsi Proyek

Proyek ini membahas penerapan **Heterogeneous Graph Neural Network (Heterogeneous GNN)** untuk memprediksi kesiapan latihan atlet sepak bola berdasarkan riwayat beban latihan dan kondisi wellness.

Kesiapan latihan atlet dapat dipengaruhi oleh berbagai faktor, seperti durasi latihan, tingkat usaha selama latihan, kelelahan, suasana hati, kualitas tidur, dan tingkat stres. Informasi tersebut saling berkaitan dan dapat memberikan gambaran mengenai kondisi atlet sebelum menjalani latihan berikutnya.

Dalam proyek ini, data direpresentasikan sebagai graf heterogen yang terdiri atas beberapa jenis simpul dan hubungan. Pendekatan tersebut digunakan agar model dapat mempelajari keterkaitan antara atlet, aktivitas latihan, dan laporan wellness dalam satu struktur graf.

Model yang dikembangkan bertujuan memprediksi nilai **readiness pada hari berikutnya (next-day readiness)** dalam bentuk nilai numerik. Dengan demikian, permasalahan ini termasuk ke dalam kategori **Node Regression**.

## Identitas Kelompok

Proyek ini disusun untuk memenuhi ujian akhir semester mata kuliah Graf Sains Data pada Program Studi S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya.

### Anggota Kelompok 9

| No. | Nama | NIM | Peran |
|---|---|---|---|
| 1. | Yanaka Sofia Pardede | 24031554065 | Ketua Kelompok |
| 2. | Desnanty Ratna Aulia | 24031554163 | Anggota |
| 3. | Shakyla Andhara Chandraningtyas | 24031554199 | Anggota |
| 4. | Annisa Ramadhani | 24031554206 | Anggota |

## Latar Belakang

Pemantauan kesiapan atlet merupakan bagian penting dalam pengelolaan latihan olahraga. Kondisi atlet dapat berubah setiap hari karena dipengaruhi oleh aktivitas latihan sebelumnya maupun kondisi fisik dan psikologis. Oleh karena itu, riwayat beban latihan dan informasi wellness perlu diperhatikan secara bersamaan untuk memperoleh gambaran yang lebih menyeluruh mengenai kesiapan atlet.

Penelitian Rossi et al. (2022) menunjukkan bahwa informasi beban latihan dapat dimanfaatkan untuk memperkirakan kondisi wellness pemain sepak bola. Sementara itu, pendekatan Heterogeneous GNN memungkinkan pemodelan data yang memiliki beragam jenis entitas dan hubungan, sebagaimana dibahas oleh Bing et al. (2023).

Berdasarkan hal tersebut, proyek ini mengembangkan model Heterogeneous GNN untuk mempelajari hubungan antara atlet, riwayat latihan, dan kondisi wellness dalam memprediksi nilai readiness pada hari berikutnya.

## Tujuan Proyek

Tujuan dari proyek ini adalah:

1. Mengolah data riwayat beban latihan dan wellness atlet sepak bola.
2. Merepresentasikan data ke dalam bentuk graf heterogen dengan beberapa jenis simpul dan hubungan.
3. Mengembangkan model Heterogeneous GNN untuk mempelajari hubungan antarentitas dalam data.
4. Memprediksi nilai readiness atlet pada hari berikutnya berdasarkan informasi yang tersedia sebelumnya.
5. Mengevaluasi performa model menggunakan metrik regresi dan membandingkannya dengan model baseline.

## Dataset

### Sumber Data

Dataset yang digunakan dalam proyek ini adalah **SoccerMon**, yang diperoleh melalui repositori Zenodo.

- Nama dataset: SoccerMon
- Sumber: [SoccerMon – Zenodo](https://zenodo.org/records/10033832)
- Berkas data yang digunakan: `subjective.zip`
- Fokus penggunaan: Data subjektif yang berkaitan dengan beban latihan dan wellness atlet.

SoccerMon merupakan dataset pemantauan atlet sepak bola yang memuat informasi aktivitas latihan dan kondisi pemain. Dalam proyek ini, data difokuskan pada laporan beban latihan dan wellness yang relevan dengan tujuan prediksi.

### Fitur yang Digunakan

**1. Fitur Training Session**

| Fitur | Keterangan |
|---|---|
| Duration | Durasi aktivitas latihan |
| RPE | Rating of Perceived Exertion, yaitu penilaian subjektif atlet terhadap tingkat usaha atau intensitas latihan |
| sRPE | Session Rating of Perceived Exertion, yaitu ukuran beban latihan berdasarkan RPE dan durasi sesi latihan |

**2. Fitur Wellness Report**

| Fitur | Keterangan |
|---|---|
| Fatigue | Tingkat kelelahan atlet |
| Mood | Kondisi suasana hati atlet |
| Sleep Duration | Durasi tidur |
| Sleep Quality | Kualitas tidur |
| Soreness | Tingkat nyeri atau rasa tidak nyaman pada otot |
| Stress | Tingkat stres |

**3. Target Prediksi**

Target yang digunakan adalah `readiness`, yaitu nilai kesiapan atlet untuk menjalani latihan. Model memprediksi nilai readiness pada hari berikutnya berdasarkan informasi riwayat latihan dan wellness yang tersedia sebelumnya.

Target readiness tidak digunakan sebagai fitur masukan model untuk menghindari kebocoran informasi (*data leakage*).

## Representasi Graf Heterogen

Data dimodelkan menggunakan graf heterogen karena memiliki beberapa jenis simpul dan hubungan yang berbeda.

### Jenis Simpul (Node)

| Jenis Simpul | Deskripsi | Jumlah Fitur |
|---|---|---:|
| Athlete | Merepresentasikan setiap atlet | Embedding 32 dimensi |
| Training Session | Merepresentasikan aktivitas atau sesi latihan atlet | 3 |
| Wellness Report | Merepresentasikan laporan kondisi wellness atlet | 6 |

### Jenis Hubungan (Edge)

| Relasi | Arah Hubungan | Deskripsi |
|---|---|---|
| `HAS_SESSION` | Athlete → Training Session | Menghubungkan atlet dengan sesi latihan yang diikutinya |
| `HAS_WELLNESS` | Athlete → Wellness Report | Menghubungkan atlet dengan laporan wellness miliknya |
| `PRECEDES` | Training Session → Wellness Report | Menghubungkan riwayat sesi latihan dengan laporan wellness berikutnya |

Relasi `PRECEDES` dibentuk dengan mempertimbangkan riwayat latihan dalam rentang 1 sampai 28 hari sebelum tanggal laporan wellness. Informasi jarak waktu antaraktivitas juga digunakan sebagai atribut hubungan.

Hubungan tersebut memungkinkan model mempelajari informasi dari aktivitas latihan sebelumnya dan mengaitkannya dengan kondisi wellness yang dicatat kemudian.

## Metode yang Digunakan

### Heterogeneous Graph Neural Network

Model utama yang dikembangkan adalah `SoccerHeteroGNN`, yaitu model pembelajaran graf yang dirancang untuk memproses beberapa jenis simpul dan hubungan.

Secara umum, arsitektur model terdiri atas:

1. **Node Embedding dan Feature Encoder**  
   Mengubah informasi setiap jenis simpul ke dalam representasi berdimensi 32 agar dapat diproses oleh model.

2. **Heterogeneous Graph Convolution**  
   Menggunakan dua lapisan `HeteroConv` untuk mempelajari informasi dari berbagai jenis hubungan dalam graf.

3. **Graph Aggregation**  
   Menggunakan `SAGEConv` untuk memproses hubungan yang melibatkan simpul Athlete dan `GATv2Conv` untuk mempelajari hubungan historis antara Training Session dan Wellness Report dengan mempertimbangkan informasi waktu.

4. **Residual Connection**  
   Mempertahankan sebagian informasi representasi sebelumnya agar informasi pada proses pembelajaran tetap dapat dimanfaatkan.

5. **Regression Head**  
   Menggunakan multilayer perceptron (MLP) dengan susunan 32 → 32 → 1 untuk menghasilkan prediksi nilai readiness.

### Proses Pelatihan Model

Model dilatih menggunakan konfigurasi berikut:

| Komponen | Konfigurasi |
|---|---|
| Problem Type | Node Regression |
| Loss Function | Mean Squared Error (MSE) |
| Optimizer | Adam |
| Data Splitting | 70% Training, 15% Validation, 15% Testing |
| Strategi Pembagian Data | Chronological Split |
| Early Stopping | Menggunakan performa validation |
| Pemilihan Model | Checkpoint dengan nilai validation MAE terendah |

Pembagian data dilakukan secara kronologis agar data pengujian berasal dari periode yang lebih baru dibandingkan data pelatihan. Statistik preprocessing juga dihitung menggunakan data training untuk menghindari kebocoran informasi dari data validation dan testing.

## Tahapan Pengerjaan

Proyek dilaksanakan melalui beberapa tahapan utama:

1. **Pengumpulan Data**  
   Mengambil dataset SoccerMon dan memilih data subjektif yang sesuai dengan kebutuhan penelitian.

2. **Data Preprocessing**  
   Melakukan pemeriksaan dan penanganan data, termasuk nilai yang hilang, konsistensi format, serta persiapan fitur yang digunakan.

3. **Exploratory Data Analysis (EDA)**  
   Mengeksplorasi karakteristik data untuk memahami distribusi fitur dan kondisi dataset sebelum pemodelan.

4. **Graph Construction**  
   Membentuk graf heterogen berdasarkan tiga jenis simpul dan hubungan yang telah ditentukan.

5. **Model Development**  
   Membangun model Heterogeneous GNN dengan pendekatan graph convolution dan attention.

6. **Model Training**  
   Melatih model menggunakan data training dan memantau performanya pada data validation.

7. **Model Evaluation**  
   Mengukur performa model menggunakan MAE, RMSE, dan R², kemudian membandingkannya dengan model baseline.

## Hasil dan Evaluasi

Performa model dievaluasi menggunakan tiga metrik regresi:

- **Mean Absolute Error (MAE):** Mengukur rata-rata selisih absolut antara nilai prediksi dan nilai sebenarnya.
- **Root Mean Squared Error (RMSE):** Mengukur besarnya kesalahan prediksi dengan memberikan penalti lebih besar pada kesalahan yang tinggi.
- **Coefficient of Determination (R²):** Mengukur seberapa besar variasi target yang dapat dijelaskan oleh model.

### Perbandingan Hasil Pengujian

Berikut merupakan hasil evaluasi pada data testing:

| Metrik | Heterogeneous GNN | Baseline |
|---|---:|---:|
| MAE | 1.1176 | 1.2738 |
| RMSE | 1.6121 | 1.7217 |
| R² | 0.0977 | -0.0292 |

### Analisis Hasil

Berdasarkan hasil pengujian, model Heterogeneous GNN menghasilkan nilai MAE dan RMSE yang lebih rendah dibandingkan model baseline. Hal ini menunjukkan bahwa model yang dikembangkan memiliki kesalahan prediksi yang lebih kecil pada data pengujian.

Nilai R² model sebesar 0.0977 menunjukkan bahwa kemampuan model dalam menjelaskan variasi nilai readiness masih terbatas. Dengan demikian, meskipun Heterogeneous GNN memberikan hasil yang lebih baik dibandingkan baseline berdasarkan ketiga metrik tersebut, performanya masih dapat ditingkatkan.

Hasil ini menunjukkan bahwa pemanfaatan hubungan antarentitas dalam graf memberikan potensi untuk mendukung prediksi kesiapan latihan atlet, tetapi masih diperlukan pengembangan lebih lanjut agar prediksi menjadi lebih baik.

## Cara Menjalankan Proyek

Ikuti langkah-langkah berikut untuk menjalankan proyek pada perangkat lokal.

### 1. Clone Repository

Buka terminal atau command prompt, kemudian jalankan:

```bash
git clone https://github.com/yanakapardede/project-graf-kel-9.git
```

Masuk ke direktori proyek:

```bash
cd project-graf-kel-9
```

### 2. Siapkan Environment Python

Disarankan menggunakan virtual environment agar dependensi proyek terpisah dari instalasi Python lainnya.

```bash
python -m venv venv
```

Aktifkan environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Instalasi Library

Jika repository menyediakan `requirements.txt`, jalankan:

```bash
pip install -r requirements.txt
```

Pastikan instalasi PyTorch dan PyTorch Geometric sesuai dengan versi Python serta lingkungan perangkat yang digunakan. Untuk konfigurasi yang sesuai, ikuti dokumentasi resmi:

- [PyTorch Installation](https://pytorch.org/get-started/locally/)
- [PyTorch Geometric Documentation](https://pytorch-geometric.readthedocs.io/)

### 4. Siapkan Dataset

Unduh dataset SoccerMon melalui tautan berikut:

[https://zenodo.org/records/10033832](https://zenodo.org/records/10033832)

Siapkan berkas `subjective.zip` dan tempatkan data hasil ekstraksi sesuai dengan lokasi dataset yang digunakan dalam notebook proyek.

### 5. Jalankan Notebook

Buka Jupyter Notebook:

```bash
jupyter notebook
```

Kemudian buka notebook utama proyek yang tersedia di repository dan jalankan setiap bagian secara berurutan, mulai dari pemrosesan data hingga evaluasi model.

**Catatan:** Pastikan lokasi dataset dan dependensi sudah sesuai dengan konfigurasi yang digunakan pada notebook.

## Referensi

1. Rossi, A., Perri, E., Cintia, P., & Iaia, F. M. (2022). Wellness Forecasting by External and Internal Workloads in Elite Soccer Players: A Machine Learning Approach. *Frontiers in Physiology, 13*, 896928. https://doi.org/10.3389/fphys.2022.896928

2. Bing, Y., et al. (2023). Heterogeneous graph neural networks analysis: a survey of techniques, evaluations and applications. *Artificial Intelligence Review, 56*, 8003–8042. https://doi.org/10.1007/s10462-022-10375-2

3. SoccerMon Dataset. Zenodo. https://zenodo.org/records/10033832

## Batasan Proyek

Beberapa hal yang perlu diperhatikan dalam memahami hasil proyek ini:

- Prediksi yang dihasilkan merupakan estimasi nilai readiness berdasarkan pola yang dipelajari dari dataset, bukan penilaian medis atau keputusan profesional mengenai kondisi atlet.
- Model menggunakan data subjektif yang berkaitan dengan beban latihan dan wellness.
- Kualitas prediksi dipengaruhi oleh ketersediaan, kelengkapan, dan karakteristik data yang digunakan.
- Nilai R² yang masih rendah menunjukkan bahwa model belum mampu menjelaskan sebagian besar variasi nilai readiness.
- Hasil penelitian ini masih dapat dikembangkan melalui eksplorasi fitur, penyesuaian arsitektur, serta pengujian pendekatan pemodelan lainnya.

## Kesimpulan

Proyek ini berhasil mengimplementasikan pendekatan Heterogeneous Graph Neural Network untuk memprediksi kesiapan latihan atlet sepak bola berdasarkan riwayat beban latihan dan kondisi wellness.

Melalui representasi graf heterogen, informasi dari Athlete, Training Session, dan Wellness Report dapat dipelajari dalam satu struktur yang saling terhubung. Hasil pengujian menunjukkan bahwa model Heterogeneous GNN memperoleh performa yang lebih baik dibandingkan baseline berdasarkan nilai MAE, RMSE, dan R².

Meskipun demikian, kemampuan model dalam menjelaskan variasi readiness masih terbatas. Oleh karena itu, hasil proyek ini dapat menjadi dasar untuk eksplorasi dan pengembangan pendekatan prediksi kesiapan latihan atlet pada penelitian selanjutnya.

---
