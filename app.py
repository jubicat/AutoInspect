import io
import streamlit as st
from PIL import Image, ImageOps
import numpy as np
import pandas as pd
from src.inference import ROOT,load_model,predict,overlay
st.set_page_config(page_title='AutoInspect',layout='wide')
st.markdown("""
<style>
.stApp{background:#0c1016;color:#e6ebf4;font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
header[data-testid=stHeader]{visibility:hidden;height:0}
.stMainBlockContainer{padding:20px 4vw 32px;max-width:1500px}
[data-testid=stVerticalBlock]{gap:12px}
.mast{display:flex;align-items:center;justify-content:space-between;padding:2px 0 6px}
.brand{display:flex;align-items:center;gap:13px}
.brand b{font-size:28px;letter-spacing:-1.2px;font-weight:720;color:#f6f8fa}
.brand b span{color:#ff9564}
.brand svg{width:45px;height:45px}
.subtitle{font-size:15px;color:#acb8c9;letter-spacing:.05px;border-left:1px solid #374151;padding:5px 0 5px 18px;margin-left:6px}
.arch{font-size:12px;font-weight:550;letter-spacing:.4px;color:#c4cfdf;display:flex;align-items:center;gap:12px}
.arch i{font-style:normal;color:#ffac84;letter-spacing:1px;font-size:11px;background:#2c201c;padding:6px 10px;border-radius:6px}
[data-baseweb=tab-list]{gap:30px;background:transparent;border-bottom:1px solid #29323e}
[data-baseweb=tab-list] button{padding:0 0 10px;height:38px;color:#98a5b8}
[data-baseweb=tab-list] button p{font-size:15px;font-weight:600}
[data-baseweb=tab-list] button[aria-selected=true]{color:#ffa477}
[data-baseweb=tab-highlight]{background:#ff925e;height:2px}
[data-baseweb=tab-border]{display:none}
[data-baseweb=tab-panel]{padding-top:18px}
[data-testid=stWidgetLabel] p{font-weight:550;font-size:14px;color:#dbe2eb}
[data-testid=stCaptionContainer] p,[data-testid=stImageCaption]{color:#a9b6c8;font-size:13px;line-height:1.4}
[data-testid=stImageCaption]{font-weight:550;letter-spacing:.2px}
[data-testid=stImage] img{border-radius:12px;max-height:43vh;object-fit:contain;background:#121922}
[data-testid=stSelectbox] [data-baseweb=select] >div{background:#1c2532;color:#f2f5fa;border:1px solid #374454;border-radius:9px}
[data-testid=stFileUploaderDropzone]{background:#141c27;border:1px dashed #455467;border-radius:11px;padding:12px 18px;color:#dde6f2}
[data-testid=stFileUploaderDropzone] small{color:#97a7bc}
[data-testid=stFileUploaderFile]{padding:0;margin:2px 0}
[data-testid=stFileUploaderFile] button{color:#a6b5c6}
[data-testid=stBaseButton-secondary], [data-testid=stDownloadButton] button{background:#1b2634;color:#e8edf4;border:1px solid #3a485b;border-radius:8px;font-weight:600}
[data-testid=stFileUploaderDropzone] button{background:#ff996b;color:#171b20;border:0;padding:6px 21px}
[data-testid=stFileUploaderDropzone] button:hover{background:#ffb48d;color:#151820}
[data-testid=stMetric]{background:#182431;padding:11px 16px;border-radius:10px;border-left:3px solid #ff9564;margin-top:8px}
[data-testid=stMetricValue]{color:#ffa477;font-size:31px;font-weight:650}
[data-testid=stSliderThumbValue]{color:#ffa477}
[data-testid=stSlider] [role=slider]{background:#ff9564}
[data-testid=stCheckbox] label[aria-checked=true]>span:first-child{background:#ff9564}
[data-testid=stCheckbox] p{color:#e4e9ef}
[data-testid=stHorizontalBlock]{gap:20px}
[data-testid=stVerticalBlockBorderWrapper]{border-color:#283545}
[data-testid=stImage]{margin-bottom:3px}
[data-testid=stHeading] h3{color:#eff4fa}
[data-testid=stMarkdownContainer] a{color:#ffae88}
@media(max-width:850px){.subtitle,.arch{display:none}.stMainBlockContainer{padding:16px}}
 .resultline{display:grid;grid-template-columns:calc(50% + 10px) 1fr auto;align-items:center;color:#eaf0fa;font-weight:600;margin:6px 0 0}
.resultline b{color:#ff9c6e;font-size:16px}
.comparetitle{color:#aebdcf;font-size:13px;letter-spacing:0.3px}
[data-testid=stImage] img{max-height:38vh}
[data-testid=stHorizontalBlock]:has(>div:nth-child(3)):not(:has(>div:nth-child(4))) [data-testid=stImage] img{max-height:15vh}
[data-testid=stFileUploaderFile] button{padding:4px 8px;background:#253344;color:#e9effa}
[data-testid=stFileUploaderDropzone]{padding:6px 10px}
[data-testid=stFileUploaderDropzone] small{display:none}
[data-testid=stFileUploaderDropzoneInstructions] span{font-size:13px}
[data-testid=stSliderThumbValue]{color:#ffa477!important}
[data-baseweb=tab-highlight]{background:#ff925e!important}
[data-baseweb=tab-list] button[aria-selected=true] p{color:#ffac85}
@media(max-width:760px){.resultline{display:flex;gap:5px;flex-wrap:wrap}}
</style>
<div class="mast">
<div class="brand">
<svg viewBox="0 0 48 48" fill="none" stroke="#ff996b" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
<rect x="1" y="1" width="46" height="46" rx="13" fill="#2e201d" stroke="none"/>
<path d="M9 18v-6h6m18 0h6v6M9 30v6h6m18 0h6v-6"/>
<path d="M13 29v-5l3-2 3-6h10l3 6 3 2v5H13Zm3-7h16m-16 4h3m10 0h3M16 29v2m16-2v2" stroke="#ffede2"/>
</svg>
<b>Auto<span>Inspect</span></b><div class="subtitle">Vehicle damage segmentation</div>
</div>
<div class="arch"><i>CarDD</i> ResNet34 + U-Net</div>
</div>""",unsafe_allow_html=True)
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
    right,left,sl,opts=st.columns([1.45,1,1,1.05],vertical_alignment="center")
    key=left.selectbox('Model',['E','F','D'],format_func=labels.get)
    threshold=sl.slider('Mask threshold',0.05,0.95,0.50,0.05)
    compare=opts.checkbox('Compare all three models',True)
    opts.caption('Test metrics use 0.50. Changing the slider only affects this preview.')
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
        st.markdown(f"""<div class="resultline"><span>Original photo</span><span>Predicted damage &nbsp; · &nbsp; Model {key}</span><b>{masks[key].mean():.1%} of image</b></div>""",unsafe_allow_html=True)
        a,b=st.columns(2)
        a.image(image,width='stretch')
        b.image(view,width='stretch')
        if compare:
            st.markdown('<div class=comparetitle>Binary masks &nbsp; / &nbsp; Predicted image coverage</div>',unsafe_allow_html=True)
            for col,(k,m) in zip(st.columns(3),masks.items()):
                col.image(m.astype('uint8')*255,caption=f'{labels[k]}  ·  {m.mean():.1%}',width='stretch')
        a.download_button('Download overlay',png(view),'overlay.png','image/png')
        b.download_button('Download binary mask',png(mask),'mask.png','image/png')
    st.caption('Research demo. The percentage measures image coverage. It cannot establish repair costs, physical severity or vehicle safety.')
with report:
    st.subheader('CarDD test split · 374 images')
    st.caption('Mean per-image scores at threshold 0.50. The highest validation IoU selected each checkpoint.')
    df=pd.read_csv(ROOT/'results/metrics/test_summary.csv',index_col=0)
    st.dataframe(df.style.format({k:'{:.2%}' for k in df.columns}),width='stretch')
    st.image(str(ROOT/'results/figures/area_analysis.png'),width=800)
    st.caption('Exploratory groups use the union of all annotated damage pixels divided by image area. Coverage depends on camera framing.')
    st.caption('The test split was inspected during the initial A–C study. D–F are follow-up experiments.')
    k=st.radio('Training history',list(labels),format_func=labels.get,horizontal=True)
    h=pd.read_csv(ROOT/'results/histories'/f'{k}_history.csv',index_col='epoch')
    a,b=st.columns(2)
    a.line_chart(h[['train_loss','val_loss']])
    b.line_chart(h[['val_iou','boundary_f1']])
