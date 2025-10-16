import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model_klasifikasi_lemon.joblib")

st.set_page_config(
	page_title="Klasifikasi lemon",
	page_icon=":lemon:"
)

 
st.title(":lemon: Klasifikasi Lemon")
st.markdown("Aplikasi machine learning untuk klasifikasi lemon Grade A, Grade B atau Reject") 

diameter = st.slider("Diameter", 7.0, 1.0, 6.0)
berat = st.slider("Berat", 90.0, 115.0, 100.0)
tebal_kulit = st.slider("Tebal Kulit", 0.2, 1.3, 4.4)
kadar_gula = st.slider("Kadar Gula", 8.0, 6.0, 9.0)
asal_daerah = st.pills("Asal Daerah", ["California", "Medan", "Malang"], default="California")
warna = st.pills("Warna", ["Hijau pekat","Kuning kehijauan","Kuning Cerah"], default="Hijau pekat")
musim_panen = st.pills("Musim Panen", ["Awal","Puncak","Akhir"], default="Awal")

if st.button("Prediksi", type="primary"):
	data = pd.DataFrame([[diameter,berat,tebal_kulit,kadar_gula,asal_daerah,warna,musim_panen]], columns=["diameter","berat","tebal_kulit","kadar_gula","asal_daerah","warna","musim_panen"])
	prediksi = model.predict(data)[0]
	presentase = max(model.predict_proba(data)[0])
	st.success(f"Prediksi *{prediksi}* dengan tingkat keyakinan *{presentase*100:.2f}%*")
	st.balloons()

st.divider()
st.caption("Dibuat dengan :lemon: oleh *Kansa Aulia*")