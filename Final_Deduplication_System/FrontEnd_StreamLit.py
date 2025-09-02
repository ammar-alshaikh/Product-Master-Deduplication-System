# Gulf Craft Deduplication Web Application

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
import io
from datetime import datetime
import base64

# Import AI deduplication system
from AI_Deduplication_Engine import ImprovedUltraPrecisePipeline
from Feature_Extraction_System import OptimalTrainingDataGenerator

# Page configuration
st.set_page_config(
    page_title="Gulf Craft - Product Deduplication System",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Gulf Craft branding
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .main {
        padding-top: 2rem;
    }
    
    .gulf-craft-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }
    
    .gulf-craft-title {
        font-family: 'Inter', sans-serif;
        font-size: 2.5rem;
        font-weight: 700;
        color: white;
        margin: 0;
        text-align: center;
    }
    
    .gulf-craft-subtitle {
        font-family: 'Inter', sans-serif;
        font-size: 1.2rem;
        font-weight: 400;
        color: #e2e8f0;
        margin: 0.5rem 0 0 0;
        text-align: center;
    }
    
    .stat-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        border-left: 5px solid #3b82f6;
        margin-bottom: 1rem;
    }
    
    .stat-number {
        font-family: 'Inter', sans-serif;
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e3a8a;
        margin: 0;
    }
    
    .stat-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.9rem;
        font-weight: 500;
        color: #64748b;
        margin: 0.25rem 0 0 0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .upload-section {
        background: #f8fafc;
        padding: 2rem;
        border-radius: 12px;
        border: 2px dashed #cbd5e1;
        margin: 2rem 0;
        text-align: center;
    }
    
    .results-table {
        margin: 2rem 0;
    }
    
    .stProgress .st-bo {
        background-color: #e2e8f0;
    }
    
    .stProgress .st-bp {
        background-color: #3b82f6;
    }
    
    .stButton > button {
        font-family: 'Inter', sans-serif;
        font-weight: 500;
        background: linear-gradient(135deg, #3b82f6 0%, #1e3a8a 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 2px 10px rgba(59, 130, 246, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(59, 130, 246, 0.4);
    }
    
    .dataframe {
        font-family: 'Inter', sans-serif;
        border-radius: 8px;
        overflow: hidden;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .download-button {
        background: white;
        color: #1e3a8a;
        border: 2px solid #e5e7eb;
        padding: 0.75rem 1.5rem;
        border-radius: 8px;
        text-decoration: none;
        font-weight: 500;
        display: inline-block;
        margin: 0.5rem;
        transition: all 0.3s ease;
        box-shadow: 0 2px 10px rgba(0,0,0,0.1);
    }
    
    .download-button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(0,0,0,0.15);
        border-color: #3b82f6;
    }
    
    .metric-container {
        display: flex;
        gap: 1rem;
        margin: 1rem 0;
    }
    
    .sidebar .sidebar-content {
        background: #f8fafc;
    }
    
    .sidebar .sidebar-content .block-container {
        padding-top: 2rem;
    }
    
    .info-panel {
        background: #f0f9ff;
        border: 1px solid #0ea5e9;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .warning-panel {
        background: #fef3c7;
        border: 1px solid #f59e0b;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .success-panel {
        background: #dcfce7;
        border: 1px solid #16a34a;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .error-panel {
        background: #fee2e2;
        border: 1px solid #dc2626;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def create_download_link(df, filename, link_text):
    # Create download link for CSV files
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}" class="download-button">{link_text}</a>'
    return href

def display_header():
    # Display header with Gulf Craft branding
    st.markdown("""
    <div class="gulf-craft-header">
        <h1 class="gulf-craft-title">🏭 Gulf Craft</h1>
        <p class="gulf-craft-subtitle">AI-Powered Product Deduplication System</p>
    </div>
    """, unsafe_allow_html=True)

def display_system_info():
    # Display system information in sidebar
    st.sidebar.markdown("## 🔧 System Information")
    
    with st.sidebar.expander("📊 AI Model Details", expanded=False):
        st.write("**Model Type:** LightGBM Gradient Boosting")
        st.write("**Features:** 26 similarity measurements")
        st.write("**Training Data:** 4,000 product pairs")
        st.write("**Confidence Levels:**")
        st.write("- High (≥95%): Auto-accept duplicates")
        st.write("- Review (85-95%): Manual review needed")
        st.write("- Low (80-85%): Careful verification required")
    
    with st.sidebar.expander("⚡ Performance", expanded=False):
        st.write("**Processing Speed:**")
        st.write("- 1,000 products: ~3 seconds")
        st.write("- 10,000 products: ~30 seconds")
        st.write("- 60,000 products: ~3 minutes")
        
        st.write("**Memory Usage:**")
        st.write("- Small files (<1MB): ~500MB RAM")
        st.write("- Large files (>10MB): ~2GB RAM")
    
    with st.sidebar.expander("📋 File Requirements", expanded=False):
        st.write("**Supported Formats:**")
        st.write("- CSV files (.csv)")
        st.write("- Excel files (.xlsx, .xls)")
        
        st.write("**Required Column:**")
        st.write("- Must have 'Product name' column")
        st.write("- Column name is case-sensitive")
        
        st.write("**Optional Column:**")
        st.write("- 'Item number' or 'Item Number' column")
        st.write("- Will be included as first column in results")
        st.write("- Auto-generated if not provided")
        
        st.write("**File Size Limits:**")
        st.write("- Maximum: 100MB")
        st.write("- Recommended: <50MB for best performance")

def load_data(uploaded_file):
    # Load and validate uploaded data
    try:
        if uploaded_file.name.endswith('.csv'):
            # Try different encodings for CSV files
            encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
            df = None
            
            for encoding in encodings:
                try:
                    uploaded_file.seek(0)
                    df = pd.read_csv(uploaded_file, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            
            if df is None:
                st.error("❌ Could not read CSV file. Please check file encoding.")
                return None
                
        elif uploaded_file.name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(uploaded_file)
        else:
            st.error("❌ Unsupported file format. Please upload CSV or Excel files.")
            return None
        
        # Check for required column
        if 'Product name' not in df.columns:
            st.error("❌ Required column 'Product name' not found in file.")
            st.write("**Available columns:**", list(df.columns))
            return None
        
        # Check for item number column (case insensitive)
        item_number_col = None
        for col in df.columns:
            if col.lower() in ['item number', 'item_number', 'itemnumber', 'item no', 'item_no']:
                item_number_col = col
                break
        
        if item_number_col:
            st.success(f"✅ Found item number column: '{item_number_col}'")
        else:
            st.warning("⚠️ No item number column found. Auto-generating item numbers.")
        
        # Remove empty product names
        original_count = len(df)
        df = df.dropna(subset=['Product name'])
        df = df[df['Product name'].str.strip() != '']
        
        if len(df) == 0:
            st.error("❌ No valid product names found in file.")
            return None
        
        if len(df) < original_count:
            st.warning(f"⚠️ Removed {original_count - len(df)} empty product names.")
        
        return df
        
    except Exception as e:
        st.error(f"❌ Error loading file: {str(e)}")
        return None

def process_duplicates(df, progress_container):
    # Process duplicates using AI system
    try:
        # Initialize AI pipeline
        with st.spinner("🔄 Initializing AI system..."):
            pipeline = ImprovedUltraPrecisePipeline()
        
        # Extract product names and item numbers
        product_names = df['Product name'].tolist()
        
        # Get item numbers if available
        item_number_col = None
        for col in df.columns:
            if col.lower() in ['item number', 'item_number', 'itemnumber', 'item no', 'item_no']:
                item_number_col = col
                break
        
        if item_number_col:
            item_numbers = df[item_number_col].tolist()
            # Convert any NaN values to auto-generated item numbers
            item_numbers = [f"ITEM_{i+1}" if pd.isna(item) or str(item).strip() == '' else str(item) 
                           for i, item in enumerate(item_numbers)]
        else:
            item_numbers = [f"ITEM_{i+1}" for i in range(len(product_names))]
        
        # Create progress bar
        progress_bar = progress_container.progress(0)
        status_text = progress_container.empty()
        
        # Process with progress updates
        status_text.text("🔍 Analyzing products...")
        progress_bar.progress(25)
        
        # Run deduplication
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"duplicate_results_{timestamp}.csv"
        
        status_text.text("🧠 Running AI analysis...")
        progress_bar.progress(50)
        
        results_df = pipeline.deduplicate_improved(product_names, output_file, item_numbers)
        
        status_text.text("📊 Generating results...")
        progress_bar.progress(75)
        
        # Create unique products list
        if not results_df.empty:
            # Get all products involved in duplicates
            duplicate_products = set()
            for _, row in results_df.iterrows():
                duplicate_products.add(row['product_1'])
                duplicate_products.add(row['product_2'])
            
            # Create unique products dataframe with item numbers as first column
            unique_products = df[~df['Product name'].isin(duplicate_products)].copy()
            
            # Ensure item number is first column
            if item_number_col and item_number_col in unique_products.columns:
                # Reorder columns to put item number first
                cols = [item_number_col] + [col for col in unique_products.columns if col != item_number_col]
                unique_products = unique_products[cols]
            elif not item_number_col:
                # Add auto-generated item numbers as first column
                unique_indices = unique_products.index.tolist()
                unique_item_numbers = [f"ITEM_{df.index.get_loc(idx)+1}" for idx in unique_indices]
                unique_products.insert(0, 'Item Number', unique_item_numbers)
        else:
            unique_products = df.copy()
            # Ensure item number is first column for unique products too
            if item_number_col and item_number_col in unique_products.columns:
                cols = [item_number_col] + [col for col in unique_products.columns if col != item_number_col]
                unique_products = unique_products[cols]
            elif not item_number_col:
                unique_products.insert(0, 'Item Number', [f"ITEM_{i+1}" for i in range(len(unique_products))])
        
        progress_bar.progress(100)
        status_text.text("✅ Analysis complete!")
        
        time.sleep(1)
        progress_container.empty()
        
        return results_df, unique_products, output_file
        
    except Exception as e:
        st.error(f"❌ Error during processing: {str(e)}")
        return None, None, None

def display_results(results_df, unique_products, original_df):
    # Display analysis results with charts and tables
    if results_df.empty:
        st.success("🎉 No duplicates found! All products appear to be unique.")
        return
    
    # Summary statistics
    st.markdown("## 📊 Analysis Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <p class="stat-number">{len(original_df):,}</p>
            <p class="stat-label">Total Products</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <p class="stat-number">{len(results_df):,}</p>
            <p class="stat-label">Duplicate Pairs</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        duplicate_count = len(set(results_df['product_1'].tolist() + results_df['product_2'].tolist()))
        st.markdown(f"""
        <div class="stat-card">
            <p class="stat-number">{duplicate_count:,}</p>
            <p class="stat-label">Products with Duplicates</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="stat-card">
            <p class="stat-number">{len(unique_products):,}</p>
            <p class="stat-label">Unique Products</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Confidence distribution chart
    st.markdown("## 📈 Confidence Distribution")
    
    confidence_counts = results_df['confidence'].value_counts()
    
    fig = px.pie(
        values=confidence_counts.values,
        names=confidence_counts.index,
        title="Duplicate Matches by Confidence Level",
        color_discrete_map={
            'High': '#16a34a',
            'Review': '#f59e0b', 
            'Low': '#dc2626'
        }
    )
    
    fig.update_layout(
        font_family="Inter",
        title_font_size=16,
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed results table
    st.markdown("## 🔍 Detailed Results")
    
    # Filter by confidence level
    confidence_filter = st.selectbox(
        "Filter by confidence level:",
        ['All', 'High', 'Review', 'Low'],
        key="confidence_filter"
    )
    
    if confidence_filter != 'All':
        filtered_results = results_df[results_df['confidence'] == confidence_filter]
    else:
        filtered_results = results_df
    
    if not filtered_results.empty:
        # Display table with explanations
        display_columns = [
            'product_1', 'product_2', 'probability', 'confidence', 
            'classification_reason', 'explanation'
        ]
        
        st.dataframe(
            filtered_results[display_columns],
            use_container_width=True,
            height=400
        )
        
        # Download buttons
        st.markdown("## 📥 Download Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Download duplicates
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            duplicates_filename = f"duplicates_{timestamp}.csv"
            
            st.markdown(
                create_download_link(results_df, duplicates_filename, f"📋 Download Duplicates ({len(results_df)} pairs)"),
                unsafe_allow_html=True
            )
        
        with col2:
            # Download unique products
            unique_filename = f"unique_products_{timestamp}.csv"
            
            st.markdown(
                create_download_link(unique_products, unique_filename, f"✨ Download Unique Products ({len(unique_products)} items)"),
                unsafe_allow_html=True
            )
    else:
        st.info(f"No duplicates found with {confidence_filter} confidence level.")

def main():
    # Main application function
    display_header()
    display_system_info()
    
    st.markdown("## 📁 Upload Product Data")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=['csv', 'xlsx', 'xls'],
        help="File must contain a 'Product name' column"
    )
    
    if uploaded_file is not None:
        # Load and validate data
        df = load_data(uploaded_file)
        
        if df is not None:
            # Display file info
            st.success(f"✅ File loaded successfully!")
            st.info(f"📊 Found {len(df):,} products to analyze")
            
            # Show sample data
            with st.expander("👀 Preview Data", expanded=False):
                st.dataframe(df.head(10), use_container_width=True)
            
            # Process button
            if st.button("🚀 Process File", type="primary"):
                progress_container = st.container()
                
                with st.spinner("Processing..."):
                    results_df, unique_products, output_file = process_duplicates(df, progress_container)
                
                if results_df is not None:
                    # Store results in session state
                    st.session_state['results_df'] = results_df
                    st.session_state['unique_products'] = unique_products
                    st.session_state['original_df'] = df
                    
                    st.success("🎉 Processing complete!")
    
    # Display results if available
    if 'results_df' in st.session_state:
        display_results(
            st.session_state['results_df'],
            st.session_state['unique_products'],
            st.session_state['original_df']
        )

if __name__ == "__main__":
    main()