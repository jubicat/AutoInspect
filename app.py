import io
import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import pandas as pd
from inference import ROOT,load_model,predict,overlay
st.set_page_config(page_title='AutoInspect',layout='wide')
st.markdown("""<div style="background:#102f36;color:white;border-radius:16px;padding:25px 32px">
<div style="color:#92e4cd;letter-spacing:3px;font-size:12px">COMPUTER VISION &nbsp; / &nbsp; CARDD</div>
<div style="font-size:38px;font-weight:700">AutoInspect</div>
<div>Vehicle damage segmentation &nbsp; · &nbsp; ResNet34 + U-Net</div></div>""",unsafe_allow_html=True)
inspect,report=st.tabs(['Inspect a photo','Experiment results'])
labels={'D':'D · 256 px','E':'E · 512 px','F':'F · 512 px + boundary'}
@st.cache_resource
def model(k):
    return load_model(k)
def png(x):
    data=io.BytesIO()
    Image.fromarray(x).save(data,format='PNG')
    return data.getvalue()
with inspect:
    left,right=st.columns([1,2])
    key=left.selectbox('Model',['E','F','D'],format_func=labels.get)
    threshold=left.slider('Mask threshold',0.05,0.95,0.50,0.05)
    compare=left.checkbox('Compare all three models',True)
    left.caption('Test metrics use 0.50. Changing the slider only affects this preview.')
    upload=right.file_uploader('Choose a vehicle photo',type=['jpeg','jpg','png','webp'])
    if not (ROOT/'AutoInspect_Advanced.zip').exists() and not all((ROOT/f'{k}_best.pth').exists() for k in labels):
        right.warning('Place AutoInspect_Advanced.zip next to app.py, then refresh.')
    elif upload:
        try:
            image=np.asarray(ImageOps.exif_transpose(Image.open(upload)).convert('RGB'))
        except Exception:
            st.error('Please choose a readable RGB photo.')
            st.stop()
        masks={k:predict(model(k),image)>=threshold for k in (labels if compare else [key])}
        view,mask=overlay(image,masks[key])
        left.metric('Predicted share of image',f'{masks[key].mean():.1%}')
        a,b=st.columns(2)
        a.image(image,caption='Original',width='stretch')
        b.image(view,caption=labels[key]+'  /  Predicted damage',width='stretch')
        if compare:
            for col,(k,m) in zip(st.columns(3),masks.items()):
                col.image(m.astype('uint8')*255,caption=f'{labels[k]}  ·  {m.mean():.1%}',width='stretch')
        a.download_button('Download overlay',png(view),'overlay.png','image/png')
        b.download_button('Download binary mask',png(mask),'mask.png','image/png')
    st.caption('Research demo. The percentage measures image coverage. It cannot establish repair costs, physical severity or vehicle safety.')
with report:
    st.subheader('CarDD test split · 374 images')
    st.caption('Mean per-image scores at threshold 0.50. The highest validation IoU selected each checkpoint.')
    df=pd.read_csv(ROOT/'test_summary.csv',index_col=0)
    st.dataframe(df.style.format({k:'{:.2%}' for k in df.columns}),width='stretch')
    st.image(str(ROOT/'area_analysis.png'),width=800)
    st.caption('Exploratory groups use the union of all annotated damage pixels divided by image area. Coverage depends on camera framing.')
    st.caption('The test split was inspected during the initial A–C study. D–F are follow-up experiments.')
    k=st.radio('Training history',list(labels),format_func=labels.get,horizontal=True)
    h=pd.read_csv(ROOT/f'{k}_history.csv',index_col='epoch')
    a,b=st.columns(2)
    a.line_chart(h[['train_loss','val_loss']])
    b.line_chart(h[['val_iou','boundary_f1']])
