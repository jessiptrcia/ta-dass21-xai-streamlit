import os
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title='DASS-21 | Penjelasan Model', page_icon='🧠', layout='wide')
st.title('Simulasi Klasifikasi dan Penjelasan DASS-21')
st.caption('Prototipe penelitian — bukan alat diagnosis, skrining klinis mandiri, atau pengganti tenaga profesional.')

with st.expander('Informasi penelitian dan sumber dataset', expanded=False):
    st.markdown(
        '''
        **Sumber dataset**

        Dataset yang digunakan untuk pengembangan model berasal dari Mendeley Data:
        *Data Set of Depression (DASS 21) and Emotional Reactivity (ERS) - Indonesian*
        (2024).

        - Platform: Mendeley Data
        - Data DASS-21 yang tercantum pada dataset: 746 observasi
        - DOI: [10.17632/sk27t97ymb.1](https://doi.org/10.17632/sk27t97ymb.1)

        **Penggunaan dalam penelitian**

        Model menggunakan tujuh item subskala depresi DASS-21, yaitu item 3, 5, 10,
        13, 16, 17, dan 21. Kategori aturan DASS-21 ditentukan berdasarkan total
        skor tujuh item tersebut.

        **Catatan:** dataset di atas merupakan sumber data untuk pelatihan dan
        evaluasi model. Jawaban yang dimasukkan pada aplikasi ini adalah input
        simulasi baru, bukan otomatis merupakan jawaban responden dari dataset.
        '''
    )

BUNDLE_PATH = 'xai_streamlit_bundle.joblib'
if not os.path.exists(BUNDLE_PATH):
    st.error('File xai_streamlit_bundle.joblib belum ditemukan. Jalankan notebook revisi sampai sel ekspor artefak selesai, lalu letakkan file bundle di folder yang sama dengan app_streamlit.py.')
    st.stop()

@st.cache_resource
def load_bundle(path):
    return joblib.load(path)

bundle = load_bundle(BUNDLE_PATH)
model = bundle['model']
model_name = bundle['model_name']
background = bundle['background']
ITEMS = bundle['items']
LABELS = bundle['labels']
GUIDANCE = bundle['item_guidance']

# Label item mengikuti aspek subskala; redaksi lengkap pernyataan harus diambil dari versi instrumen berlisensi/terverifikasi.
ITEM_ASPECTS = {k: v['aspek'] for k, v in GUIDANCE.items()}


def score_category(total):
    if total <= 4: return 'Normal'
    if total <= 6: return 'Mild'
    if total <= 10: return 'Moderate'
    if total <= 13: return 'Severe'
    return 'Extremely Severe'


def extract_class_shap(shap_output, expected, class_pos, n_features):
    raw = getattr(shap_output, 'values', shap_output)
    arr = np.asarray(raw, dtype=float)
    if isinstance(shap_output, list):
        arr = np.asarray(shap_output[class_pos], dtype=float)
    elif arr.ndim == 3:
        if arr.shape[0] == 1 and arr.shape[1] == n_features:
            arr = arr[0, :, class_pos]
        elif arr.shape[0] > class_pos and arr.shape[1] == 1 and arr.shape[2] == n_features:
            arr = arr[class_pos, 0, :]
        else:
            raise ValueError(f'Bentuk SHAP tidak dikenali: {arr.shape}')
    elif arr.ndim == 2:
        if arr.shape == (1, n_features): arr = arr[0]
        elif arr.shape == (n_features, 1): arr = arr[:, 0]
        else: raise ValueError(f'Bentuk SHAP tidak dikenali: {arr.shape}')
    elif arr.ndim != 1:
        raise ValueError(f'Bentuk SHAP tidak dikenali: {arr.shape}')
    arr = np.asarray(arr, dtype=float).reshape(-1)
    if len(arr) != n_features: raise ValueError('Jumlah nilai SHAP tidak sesuai jumlah fitur.')
    base = getattr(shap_output, 'base_values', expected)
    b = np.asarray(base, dtype=float)
    if b.ndim == 0: base_value = float(b)
    else:
        flat = b.reshape(-1)
        base_value = float(flat[class_pos] if len(flat) > class_pos else flat[0])
    return arr, base_value


def explain(row):
    pred = int(model.predict(row)[0])
    classes = [int(c) for c in model.classes_]
    class_pos = classes.index(pred)
    prob = float(model.predict_proba(row)[0, class_pos])
    if model_name in ['Random Forest', 'Decision Tree']:
        explainer = shap.TreeExplainer(model, data=background,
            feature_perturbation='interventional', model_output='probability')
        shap_out = explainer(row)
        values, base = extract_class_shap(shap_out, explainer.expected_value, class_pos, len(ITEMS))
    else:
        masker = shap.maskers.Independent(background)
        explainer = shap.Explainer(model.predict_proba, masker, algorithm='permutation')
        shap_out = explainer(row, max_evals=2 * len(ITEMS) + 1)
        values, base = extract_class_shap(shap_out, None, class_pos, len(ITEMS))
    err = abs(base + values.sum() - prob)
    tab = pd.DataFrame({
        'Item': ITEMS,
        'Aspek': [ITEM_ASPECTS[i] for i in ITEMS],
        'Skor jawaban': row.iloc[0].values.astype(int),
        'Nilai SHAP': values,
        '|SHAP|': np.abs(values),
        'Arah': np.where(values > 0, 'Meningkatkan probabilitas kelas prediksi',
                 np.where(values < 0, 'Menurunkan probabilitas kelas prediksi', 'Netral'))
    }).sort_values('|SHAP|', ascending=False).reset_index(drop=True)
    return pred, prob, base, values, err, tab

st.subheader('1. Masukkan jawaban responden')
st.info('Masukkan skor jawaban sesuai pilihan respons DASS-21 yang digunakan dalam penelitian. Skor 0–3 harus mengikuti petunjuk instrumen; jangan mengubah redaksi atau periode pertanyaan.')

with st.expander('Legenda skor jawaban 0–3', expanded=True):
    score_legend = pd.DataFrame({
        'Skor': [0, 1, 2, 3],
        'Makna respons': [
            'Tidak berlaku sama sekali',
            'Berlaku sampai tingkat tertentu / kadang-kadang',
            'Berlaku cukup sering / sebagian besar waktu',
            'Sangat berlaku / hampir sepanjang waktu'
        ]
    })
    st.table(score_legend)
    st.caption(
        'Legenda ini merupakan padanan ringkas dari skala respons DASS-21. '
        'Pastikan redaksi pilihan respons dan periode pengisian pada kuesioner '
        'yang digunakan tetap mengikuti versi instrumen Bahasa Indonesia '
        'yang menjadi acuan penelitian.'
    )

with st.form('respondent_form'):
    cols = st.columns(2)
    answers = {}
    for idx, item in enumerate(ITEMS):
        with cols[idx % 2]:
            answers[item] = st.select_slider(
                f'{item} — {ITEM_ASPECTS[item]}',
                options=[0, 1, 2, 3], value=0,
                help='Gunakan skor sesuai respons pada instrumen yang digunakan.'
            )
    submitted = st.form_submit_button('Analisis jawaban', type='primary')

if submitted:
    row = pd.DataFrame([[answers[i] for i in ITEMS]], columns=ITEMS)
    total = int(row.sum(axis=1).iloc[0])
    rule = score_category(total)
    try:
        pred, prob, base, values, err, local = explain(row)
        model_cat = LABELS[pred]
        st.subheader('2. Hasil klasifikasi')
        c1, c2, c3 = st.columns(3)
        c1.metric('Total skor mentah', total)
        c2.metric('Kategori aturan DASS-21', rule)
        c3.metric('Prediksi model', model_cat, f'Probabilitas kelas: {prob:.1%}')
        st.caption(
            'Probabilitas kelas merupakan keluaran model untuk kelas yang diprediksi, '
            'bukan probabilitas diagnosis atau ukuran kepastian kondisi klinis.'
        )
        if model_cat != rule:
            st.warning('Prediksi model berbeda dari kategori berdasarkan aturan skor. Untuk kategorisasi instrumen, gunakan aturan penskoran DASS-21 sebagai acuan; jangan gunakan prediksi model untuk menggantikannya.')
        else:
            st.success('Prediksi model sama dengan kategori berdasarkan aturan skor pada simulasi ini.')

        st.subheader('3. Penjelasan SHAP individual')
        st.caption(f'Model: {model_name}. SHAP menjelaskan kontribusi fitur terhadap probabilitas kelas prediksi ({model_cat}), bukan penyebab depresi.')
        st.write(f'Nilai dasar probabilitas: **{base:.4f}** · Probabilitas model: **{prob:.4f}** · Error aditivitas: **{err:.6f}**')
        st.caption(
            'Nilai SHAP positif mendorong probabilitas kelas prediksi menjadi lebih tinggi, '
            'sedangkan nilai negatif mendorongnya menjadi lebih rendah. Besarnya kontribusi '
            'menjelaskan perilaku model pada input ini, bukan hubungan sebab-akibat.'
        )
        st.dataframe(local, use_container_width=True, hide_index=True)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        plot_data = local.sort_values('Nilai SHAP')
        ax.barh(plot_data['Item'], plot_data['Nilai SHAP'])
        ax.axvline(0, linewidth=0.8)
        ax.set_xlabel('Nilai SHAP pada probabilitas kelas prediksi')
        ax.set_title('Kontribusi lokal item terhadap kelas prediksi')
        st.pyplot(fig)
        plt.close(fig)

        st.subheader('4. Informasi edukatif dan tindak lanjut')
        if model_cat != rule:
            rec = pd.DataFrame([{'Status':'Ditahan – perlu peninjauan', 'Item':'-',
                'Penjelasan':'Kategori prediksi berbeda dari aturan skor DASS-21.',
                'Informasi':'Jangan menurunkan rekomendasi individual dari prediksi yang tidak sesuai. Tampilkan hasil aturan skor dan sarankan konsultasi profesional bila dibutuhkan.'}])
        else:
            candidates = local[(local['Skor jawaban'] >= 2) & (local['Nilai SHAP'] > 0)].sort_values('Nilai SHAP', ascending=False).head(3)
            rows = []
            for _, r in candidates.iterrows():
                g = GUIDANCE[r['Item']]
                rows.append({'Item':r['Item'], 'Skor':int(r['Skor jawaban']), 'Nilai SHAP':float(r['Nilai SHAP']),
                    'Aspek':g['aspek'], 'Informasi edukatif':g['edukasi'], 'Saran tindak lanjut':g['tindak_lanjut']})
            if rows:
                rec = pd.DataFrame(rows)
            else:
                rec = pd.DataFrame([{'Item':'Edukasi umum', 'Skor':'-', 'Nilai SHAP':'-', 'Aspek':'Tidak ada item yang memenuhi aturan rekomendasi item-spesifik.',
                    'Informasi edukatif':'Jaga keterhubungan sosial, rutinitas harian yang realistis, dan aktivitas yang bermakna sesuai kemampuan.',
                    'Saran tindak lanjut':'Jika mengalami kesulitan atau kekhawatiran, pertimbangkan berbicara dengan tenaga kesehatan.'}])
        st.dataframe(rec, use_container_width=True, hide_index=True)
        st.caption('Aturan rekomendasi: skor item ≥2 dan SHAP positif pada kelas prediksi. Ini aturan prototipe yang harus ditinjau ahli; bukan ambang klinis.')

        st.subheader('5. Unduh hasil simulasi')
        summary = pd.DataFrame([{'Model':model_name, 'Total skor':total, 'Kategori aturan DASS-21':rule,
            'Kategori prediksi model':model_cat, 'Probabilitas kelas prediksi':prob,
            'Kategori sesuai':model_cat==rule, 'SHAP base value':base, 'SHAP additivity error':err}])
        from io import BytesIO
        buffer = BytesIO()
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            summary.to_excel(writer, sheet_name='Ringkasan', index=False)
            local.to_excel(writer, sheet_name='SHAP Individual', index=False)
            rec.to_excel(writer, sheet_name='Rekomendasi', index=False)
        st.download_button('Unduh hasil analisis Excel', data=buffer.getvalue(),
            file_name='hasil_simulasi_DASS21_XAI.xlsx', mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    except Exception as e:
        st.error(f'Analisis gagal: {e}')

st.divider()
st.subheader('Sumber dan batasan')
st.markdown("""- [WHO – Depression fact sheet](https://www.who.int/en/news-room/fact-sheets/detail/depression): informasi umum, self-care, dukungan sosial, dan mencari bantuan.
- [WHO – Doing What Matters in Times of Stress](https://www.who.int/publications/i/item/9789240003927): panduan keterampilan pengelolaan stres, termasuk grounding.
- [Kemenkes RI – FAQ Healing119.id](https://kesprimkom.kemkes.go.id/assets/uploads/contents/others/FAQ_Cegah_Bunuh_Diri%2C_Dukung_Kesehatan_Jiwa__Kenali_Layanan_Healing119.id.pdf): dukungan emosional dan rujukan di Indonesia.

**Penting:** DASS-21 adalah instrumen pengukuran/skrining gejala, bukan diagnosis. Nilai SHAP bukan bukti sebab-akibat. Rekomendasi di aplikasi ini merupakan materi edukatif awal, belum divalidasi sebagai intervensi klinis dan harus ditinjau tenaga ahli sebelum penggunaan nyata.""")
