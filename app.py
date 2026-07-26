import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from train_model import CarFeatureCleaner, build_preprocessor

# keep this alias so joblib loads without attribute errors
import __main__
__main__.CarFeatureCleaner = CarFeatureCleaner

st.set_page_config(
    page_title="UNLOX | Indian Pre-Owned Car Valuation Studio",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# custom css for clean layout
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.hero-banner {
    background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 50%, #6366f1 100%);
    padding: 2.5rem 2rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    box-shadow: 0 10px 30px -10px rgba(59, 130, 246, 0.5);
    text-align: center;
    border: 1px solid rgba(255, 255, 255, 0.15);
}

.hero-banner h1 {
    color: #ffffff;
    font-weight: 800;
    font-size: 2.6rem;
    margin-bottom: 0.5rem;
    letter-spacing: -0.025em;
}

.hero-banner p {
    color: #e0e7ff;
    font-size: 1.15rem;
    max-width: 750px;
    margin: 0 auto;
    font-weight: 400;
}

.val-card {
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.25);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.val-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 15px 25px -5px rgba(59, 130, 246, 0.35);
    border-color: rgba(59, 130, 246, 0.6);
}

.val-card-title {
    color: #94a3b8;
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.5rem;
}

.val-card-price {
    color: #38bdf8;
    font-size: 2.1rem;
    font-weight: 800;
    margin-bottom: 0.25rem;
}

.val-card-sub {
    color: #cbd5e1;
    font-size: 0.85rem;
}

.highlight-card {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(5, 150, 105, 0.3) 100%);
    border: 1px solid rgba(52, 211, 153, 0.5);
}
.highlight-card .val-card-price {
    color: #34d399;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background-color: rgba(15, 23, 42, 0.7);
    padding: 8px;
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.08);
}
.stTabs [data-baseweb="tab"] {
    height: 48px;
    border-radius: 8px;
    padding: 0 24px;
    font-weight: 600;
    color: #94a3b8;
    transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
    color: #ffffff !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.4);
}

.info-box {
    background: rgba(59, 130, 246, 0.12);
    border-left: 4px solid #3b82f6;
    padding: 1rem 1.25rem;
    border-radius: 0 8px 8px 0;
    margin: 1rem 0;
    color: #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
    <h1>UNLOX Pre-Owned Car Valuation Studio</h1>
    <p>Used Car Resale Price Prediction & Market Analysis</p>
</div>
""", unsafe_allow_html=True)


# cache model and dataset for speed
@st.cache_resource
def load_pipeline():
    if os.path.exists('car_price_pipeline.joblib'):
        return joblib.load('car_price_pipeline.joblib')
    return None

@st.cache_data
def load_training_data():
    if os.path.exists('Cap_Training_Data_2025.csv'):
        df = pd.read_csv('Cap_Training_Data_2025.csv')
        df.columns = df.columns.str.strip()
        df = df[(df['Price'] >= 10000) & (df['Price'] <= 50000000)].copy()
        cleaner = CarFeatureCleaner()
        return cleaner.fit_transform(df)
    return None

@st.cache_data
def load_metrics():
    if os.path.exists('model_metrics.json'):
        with open('model_metrics.json', 'r') as f:
            return json.load(f)
    return None

pipeline = load_pipeline()
df_train = load_training_data()
metrics_data = load_metrics()

if pipeline is None:
    st.warning("⚠️ Serialized model pipeline (`car_price_pipeline.joblib`) not found! Please run `python train_model.py` first.")
    st.stop()

# fallback values if dataset not loaded
if df_train is not None:
    makers_list = sorted(df_train['Maker'].unique())
    maker_to_models = df_train.groupby('Maker')['model'].apply(lambda x: sorted(list(set(x)))).to_dict()
    locations_list = sorted(df_train['Location'].dropna().unique())
else:
    makers_list = ['skoda', 'toyota', 'audi', 'bmw', 'nissan', 'hyundai', 'fiat', 'maserati']
    maker_to_models = {'skoda': ['octavia', 'superb', 'rapid']}
    locations_list = ['Mumbai', 'Bangalore', 'Coimbatore', 'Kochi', 'Jaipur', 'Kolkata', 'Pune', 'Chennai', 'Delhi', 'Ahmedabad', 'Hyderabad']

tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Real-Time Valuation Studio",
    "📊 Visual Insights Dashboard",
    "⚡ Bulk Prediction Studio",
    "🧠 ML Explainability & Deliverables"
])


with tab1:
    st.subheader("Car Resale Valuation & Price Calculator")
    st.markdown("Select your car details below to get an estimated resale price in ₹.")
    
    col_form, col_result = st.columns([1, 1.3], gap="large")
    
    with col_form:
        with st.container(border=True):
            st.markdown("#### 🛠️ Car Specifications")
            c1, c2 = st.columns(2)
            with c1:
                sel_maker = st.selectbox("Manufacturer (Maker)", makers_list, index=0)
            with c2:
                avail_models = maker_to_models.get(sel_maker, ['unknown'])
                sel_model = st.selectbox("Vehicle Model", avail_models, index=0)
                
            c3, c4 = st.columns(2)
            with c3:
                sel_location = st.selectbox("City / Location", locations_list, index=0)
            with c4:
                sel_owner = st.selectbox("Owner History", ["First", "Second", "Third", "Fourth & Above"], index=0)
                
            c5, c6 = st.columns(2)
            with c5:
                sel_fuel = st.selectbox("Fuel Type", ["diesel", "petrol"], index=0)
            with c6:
                sel_trans = st.selectbox("Transmission", ["man", "auto"], format_func=lambda x: "Manual" if x=="man" else "Automatic")
                
            c7, c8 = st.columns(2)
            with c7:
                sel_body = st.selectbox("Body Type", ["compact", "van", "unknown"], index=0)
            with c8:
                sel_vroom = st.slider("Vroom Audit Rating", min_value=4, max_value=8, value=6, step=1)
                
            st.markdown("#### 📏 Mileage & Age")
            sel_age = st.slider("Vehicle Age (Years)", min_value=0, max_value=30, value=4, step=1)
            sel_dist = st.slider("Kilometers Driven (Distance)", min_value=0, max_value=300000, value=45000, step=2500)
            
            st.markdown("#### ⚙️ Engine Details")
            e1, e2 = st.columns(2)
            with e1:
                sel_disp = st.number_input("Engine Displacement (cc)", min_value=800, max_value=5000, value=1968, step=50)
            with e2:
                sel_power = st.number_input("Engine Power (HP)", min_value=30, max_value=500, value=120, step=5)

    with col_result:
        input_df = pd.DataFrame([{
            'Maker': sel_maker,
            'model': sel_model,
            'Location': sel_location,
            'Distance': float(sel_dist),
            'Owner Type': sel_owner,
            'manufacture_year': 2025 - sel_age,
            'Age of car': int(sel_age),
            'engine_displacement': int(sel_disp),
            'engine_power': float(sel_power),
            'body_type': sel_body,
            'Vroom Audit Rating': int(sel_vroom),
            'transmission': sel_trans,
            'door_count': 4.0,
            'seat_count': 5.0,
            'fuel_type': sel_fuel
        }])
        
        pred_log = pipeline.predict(input_df)[0]
        pred_inr = max(np.expm1(pred_log), 10000.0)
        
        fair_min = pred_inr * 0.95
        fair_max = pred_inr * 1.05
        bargain_price = pred_inr * 0.92
        dealer_price = pred_inr * 1.08
        
        st.markdown("### 🎯 Estimated Resale Price & Market Range")
        
        r1, r2 = st.columns(2)
        with r1:
            st.markdown(f"""
            <div class="val-card highlight-card">
                <div class="val-card-title">Estimated Fair Market Value</div>
                <div class="val-card-price">₹{pred_inr:,.0f}</div>
                <div class="val-card-sub">ML Point Prediction</div>
            </div>
            """, unsafe_allow_html=True)
        with r2:
            st.markdown(f"""
            <div class="val-card">
                <div class="val-card-title">Fair Market Range (±5%)</div>
                <div class="val-card-price">₹{fair_min:,.0f} - ₹{fair_max:,.0f}</div>
                <div class="val-card-sub">Recommended Buying/Selling Price</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.write("")
        r3, r4 = st.columns(2)
        with r3:
            st.markdown(f"""
            <div class="val-card">
                <div class="val-card-title">💡 Bargain Price</div>
                <div class="val-card-price" style="color:#60a5fa;">₹{bargain_price:,.0f}</div>
                <div class="val-card-sub">Good Deal Threshold (-8%)</div>
            </div>
            """, unsafe_allow_html=True)
        with r4:
            st.markdown(f"""
            <div class="val-card">
                <div class="val-card-title">🏢 Dealer Resale Price</div>
                <div class="val-card-price" style="color:#f472b6;">₹{dealer_price:,.0f}</div>
                <div class="val-card-sub">Showroom Margin (+8%)</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("""
        <div class="info-box">
            <b>Note:</b> Our prediction is calculated based on vehicle age depreciation, city-wise market demand across India, mileage driven, and engine specs.
        </div>
        """, unsafe_allow_html=True)
        
        if df_train is not None:
            maker_avg = df_train[df_train['Maker'] == sel_maker]['Price'].median()
            overall_avg = df_train['Price'].median()
            
            comp_df = pd.DataFrame({
                'Category': ['This Configured Car', f'{sel_maker.upper()} Maker Avg', 'Overall Market Avg'],
                'Valuation (INR)': [pred_inr, maker_avg, overall_avg]
            })
            
            fig_comp = px.bar(
                comp_df, x='Valuation (INR)', y='Category', orientation='h',
                color='Category', text_auto='.2s',
                color_discrete_sequence=['#38bdf8', '#818cf8', '#94a3b8'],
                title=f"Price Comparison vs. Market Averages"
            )
            fig_comp.update_layout(showlegend=False, height=260, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_comp, use_container_width=True)


with tab2:
    st.subheader("📊 Indian Automotive Market Insights Dashboard")
    st.markdown("Look at price trends, age depreciation, and city-wise average prices from over 53,000 used cars.")
    
    if df_train is None:
        st.error("Training dataset not loaded. Cannot display charts.")
    else:
        fc1, fc2 = st.columns(2)
        with fc1:
            dash_maker = st.multiselect("Filter Manufacturers:", makers_list, default=makers_list[:4])
        with fc2:
            dash_fuel = st.multiselect("Filter Fuel Types:", ["diesel", "petrol"], default=["diesel", "petrol"])
            
        filtered_df = df_train[
            (df_train['Maker'].isin(dash_maker)) & 
            (df_train['fuel_type'].isin(dash_fuel))
        ]
        
        row_d1, row_d2 = st.columns(2)
        with row_d1:
            age_agg = filtered_df.groupby(['Age of car', 'Maker'])['Price'].median().reset_index()
            fig_dep = px.line(
                age_agg, x='Age of car', y='Price', color='Maker', markers=True,
                title="📈 Car Depreciation Curve (Median Price vs. Age)",
                labels={'Price': 'Median Resale Price (INR)', 'Age of car': 'Vehicle Age (Years)'},
                color_discrete_sequence=px.colors.qualitative.Bold
            )
            fig_dep.update_layout(height=380, hovermode="x unified")
            st.plotly_chart(fig_dep, use_container_width=True)
            
        with row_d2:
            # sample 2000 rows to avoid UI lag
            fig_mil = px.scatter(
                filtered_df.sample(min(2000, len(filtered_df))), x='Distance', y='Price', color='fuel_type',
                size='engine_power', hover_data=['model', 'Location'],
                title="🛣️ Mileage vs. Resale Price (2,000 Cars Sampled)",
                labels={'Price': 'Price (INR)', 'Distance': 'Kilometers Driven'},
                color_discrete_map={'diesel': '#f97316', 'petrol': '#3b82f6'},
                log_y=True
            )
            fig_mil.update_xaxes(range=[0, 250000])
            fig_mil.update_layout(height=380)
            st.plotly_chart(fig_mil, use_container_width=True)
            
        row_d3, row_d4 = st.columns(2)
        with row_d3:
            loc_agg = filtered_df.groupby('Location')['Price'].median().sort_values(ascending=False).reset_index()
            fig_loc = px.bar(
                loc_agg, x='Location', y='Price', color='Price',
                title="🏙️ Median Car Prices Across Indian Cities",
                labels={'Price': 'Median Price (INR)'},
                color_continuous_scale="Viridis"
            )
            fig_loc.update_layout(height=380)
            st.plotly_chart(fig_loc, use_container_width=True)
            
        with row_d4:
            fig_box = px.box(
                filtered_df, x='transmission', y='Price', color='fuel_type',
                title="⚙️ Price Distribution by Transmission & Fuel Type",
                labels={'Price': 'Price (INR - Log Scale)', 'transmission': 'Transmission'},
                color_discrete_map={'diesel': '#10b981', 'petrol': '#6366f1'},
                log_y=True
            )
            fig_box.update_layout(height=380)
            st.plotly_chart(fig_box, use_container_width=True)


with tab3:
    st.subheader("⚡ Bulk Prediction for CSV Files")
    st.markdown("Upload a test dataset in CSV format to run predictions for multiple cars at once and download the results.")
    
    uploaded_file = st.file_uploader("Upload CSV Dataset for Bulk Prediction", type=["csv"])
    
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            batch_df.columns = batch_df.columns.str.strip()
            st.success(f"Successfully loaded batch dataset with **{len(batch_df):,} rows** and **{len(batch_df.columns)} columns**.")
            
            with st.expander("🔍 Inspect Input Batch Schema (First 5 Rows)", expanded=True):
                st.dataframe(batch_df.head(5), use_container_width=True)
                
            if st.button("🚀 Run Bulk Price Predictions", type="primary"):
                with st.spinner("Cleaning data and predicting resale prices..."):
                    ignore_cols_batch = ['ID', 'Price']
                    batch_feats = [c for c in batch_df.columns if c not in ignore_cols_batch]
                    
                    preds_log_batch = pipeline.predict(batch_df[batch_feats])
                    preds_inr_batch = np.clip(np.expm1(preds_log_batch), a_min=10000, a_max=None)
                    
                    output_df = batch_df.copy()
                    output_df['Predicted_Price_INR'] = np.round(preds_inr_batch, 2)
                    
                    output_df['Fair_Range_Min'] = np.round(preds_inr_batch * 0.95, 2)
                    output_df['Fair_Range_Max'] = np.round(preds_inr_batch * 1.05, 2)
                    
                st.markdown("### ✅ Bulk Prediction Summary")
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Total Cars Evaluated", f"{len(output_df):,}")
                b2.metric("Mean Predicted Price", f"₹{output_df['Predicted_Price_INR'].mean():,.0f}")
                b3.metric("Min Valuation", f"₹{output_df['Predicted_Price_INR'].min():,.0f}")
                b4.metric("Max Valuation", f"₹{output_df['Predicted_Price_INR'].max():,.0f}")
                
                st.markdown("#### 📋 Preview Results (Top 50 Rows)")
                st.dataframe(
                    output_df[['ID', 'Maker', 'model', 'Location', 'Age of car', 'Distance', 'Predicted_Price_INR', 'Fair_Range_Min', 'Fair_Range_Max']].head(50),
                    use_container_width=True
                )
                
                csv_export = output_df[['ID', 'Predicted_Price_INR']].rename(columns={'Predicted_Price_INR': 'Price'}).to_csv(index=False)
                st.download_button(
                    label="⬇️ Download Formatted Submission CSV (ID, Price)",
                    data=csv_export,
                    file_name="Sample_Submission_Batch.csv",
                    mime="text/csv",
                    type="primary"
                )
        except Exception as e:
            st.error(f"Error processing uploaded CSV: {str(e)}")
    else:
        st.info("💡 Pro-Tip: You can upload `Cap_Test_Data_2025.csv` directly into this drag-and-drop zone to test batch processing!")


with tab4:
    st.subheader("🧠 Algorithm Comparison & Project Deliverables")
    st.markdown("Compare accuracy across different regression algorithms, see top feature importances, and download project files.")
    
    col_exp1, col_exp2 = st.columns([1.2, 1], gap="large")
    
    with col_exp1:
        st.markdown("#### 🏆 Algorithm Performance Comparison (Validation Split)")
        if metrics_data and 'model_comparison' in metrics_data:
            comp_table = pd.DataFrame(metrics_data['model_comparison']).T
            comp_table = comp_table.rename(columns={'Time_s': 'Training Time (s)'})
            st.dataframe(
                comp_table.style.highlight_max(subset=['R2'], color='rgba(16, 185, 129, 0.3)')
                              .highlight_min(subset=['RMSE', 'MAE'], color='rgba(16, 185, 129, 0.3)'),
                use_container_width=True
            )
            st.markdown(f"**Selected Production Model:** `{metrics_data.get('best_model', 'Tuned XGBoost')}`")
        else:
            st.info("Model evaluation summary (`model_metrics.json`) not available. Run `train_model.py` to generate benchmarks.")
            
        st.markdown("#### 🔬 Pipeline Integrity & Zero Leakage Architecture")
        st.markdown("""
        - **Cleaning extra spaces**: Strips leading and trailing spaces from column names (`'Distance '` $\rightarrow$ `'Distance'`).
        - **Fixing missing years**: Calculates missing manufacture years using the age of the car (`2025 - Age of car`).
        - **No data leakage**: Our cleaner class (`CarFeatureCleaner`) calculates brand and age medians on the training data only so validation results stay honest.
        - **Log price transform**: We train on $\log(1 + \text{Price})$ because used car prices range from cheap hatchbacks to luxury sedans.
        """)

    with col_exp2:
        st.markdown("#### 🌟 Global Feature Importances (What Drives Value?)")
        if metrics_data and 'feature_importances' in metrics_data:
            imp_dict = metrics_data['feature_importances']
            imp_df = pd.DataFrame(list(imp_dict.items()), columns=['Feature', 'Importance']).head(8)
            
            fig_imp = px.bar(
                imp_df, x='Importance', y='Feature', orientation='h',
                title="Top 8 Drivers of Car Valuation (XGBoost Gain)",
                color='Importance', color_continuous_scale="magma"
            )
            fig_imp.update_layout(height=320, yaxis={'categoryorder': 'total ascending'}, showlegend=False)
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Feature importances not loaded.")
            
        st.markdown("#### 📦 Download Project Deliverables")
        d1, d2 = st.columns(2)
        with d1:
            if os.path.exists('Car_Price_Prediction_Pipeline.ipynb'):
                with open('Car_Price_Prediction_Pipeline.ipynb', 'rb') as f:
                    st.download_button(
                        label="📓 Download Jupyter Notebook",
                        data=f,
                        file_name="Car_Price_Prediction_Pipeline.ipynb",
                        mime="application/x-ipynb+json",
                        use_container_width=True
                    )
            else:
                st.button("📓 Notebook Not Built", disabled=True, use_container_width=True)
        with d2:
            if os.path.exists('Sample_Submission.csv'):
                with open('Sample_Submission.csv', 'rb') as f:
                    st.download_button(
                        label="📄 Download Sample Submission CSV",
                        data=f,
                        file_name="Sample_Submission.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
            else:
                st.button("📄 Submission Not Generated", disabled=True, use_container_width=True)
