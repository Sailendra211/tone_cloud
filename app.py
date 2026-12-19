from pathlib import Path
import json
import zipfile
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title='Tone Lab - Saved Results', layout='wide')
def show_chart(figure, **kwargs):
    st.plotly_chart(figure, **kwargs)

archive_path=Path(__file__).with_name('Conversational_Tone_Results.zip')
try:
    with zipfile.ZipFile(archive_path) as archive:
        mat=pd.read_csv(archive.open('human_40_tone_ratings.csv'),index_col=0)
        group_human=pd.read_csv(archive.open('human_revised_group_ratings.csv'),index_col=0)
        tone_model=pd.read_csv(archive.open('qwen_tone_ratings.csv'),index_col=0)
        group_model=pd.read_csv(archive.open('qwen_revised_group_ratings.csv'),index_col=0)
        GROUPS=json.loads(archive.read('revised_group_mapping.json'))
except (OSError, zipfile.BadZipFile, KeyError, ValueError) as e:
    st.error(f'Could not load the saved results archive: {e}')
    st.stop()
st.title('Tone Lab')
st.write('Explore previously evaluated human and Qwen judgments of conversational tone.')
st.info('These are saved results from a previous experiment. This demo does not run a model or make live predictions.')
tab1,tab2,tab3=st.tabs(['The study','Evaluation results','Explore a sentence'])
with tab1:
    st.header('How humans and language models perceive tone')
    st.write('Huang and colleagues used Sampling with People to elicit tones and sentences, then asked people and GPT-4 to rate how strongly 40 tones fit 80 sentences. They compared patterns in those ratings to study alignment.')
    st.link_button('Read the ACL 2024 paper','https://aclanthology.org/2024.acl-long.565/')
    a,b,c=st.columns(3);a.metric('Evaluation sentences',len(mat));b.metric('Conversational tones',len(mat.columns));c.metric('Human participants in study','1,339')
    st.subheader('The evaluation set')
    st.write('Each sentence has human average ratings from 1 (weak) to 5 (strong) for every tone. These are not single-label ground truths. Sentences were elicited from humans and GPT-4.')
    avg=mat.mean().sort_values(ascending=False).rename_axis('Tone').reset_index(name='Average rating')
    show_chart(px.bar(avg,x='Tone',y='Average rating',color='Average rating',color_continuous_scale='Blues',range_y=[0,5]),use_container_width=True)
    st.caption('Average human rating across the 80 sentences; a higher bar does not mean that tone is a sentiment class.')
    with st.expander('Browse sentences and human ratings'):
        s=st.selectbox('Sentence',mat.index.tolist(),key='browse');st.dataframe(mat.loc[s].sort_values(ascending=False).rename('Human average').to_frame(),use_container_width=True)
    st.subheader('Two ways to explore the ratings')
    st.write('The 40-tone task follows the paper’s rating idea. The six-group task is our custom extension: each human group reference is the maximum of its member tones. Groups are research conveniences, not validated sentiment labels.')
    with st.expander('See the custom groups'):
        for g,ts in GROUPS.items():st.write(f'**{g}:** '+', '.join(ts))
with tab2:
    st.header('Previously evaluated results')
    saved_mode=st.radio('Evaluation', ['40 tones', 'Six custom groups'], horizontal=True, key='saved_mode')
    archive_path=Path(__file__).with_name('Conversational_Tone_Results.zip')
    try:
        with zipfile.ZipFile(archive_path) as archive:
            def read_saved_csv(name, **kwargs):
                with archive.open(name) as saved_file:
                    return pd.read_csv(saved_file, **kwargs)
            config=json.loads(archive.read('revised_experiment_config.json'))
            summary=read_saved_csv('evaluation_summary_revised.csv')
            is_tones=saved_mode=='40 tones'
            label='40-tone rating' if is_tones else 'Revised six-group rating'
            result=summary.loc[summary['Experiment']==label].iloc[0]
            metrics=read_saved_csv('per_tone_metrics.csv' if is_tones else 'revised_group_per_category.csv')
            human=read_saved_csv('human_40_tone_ratings.csv' if is_tones else 'human_revised_group_ratings.csv', index_col=0)
            model_ratings=read_saved_csv('qwen_tone_ratings.csv' if is_tones else 'qwen_revised_group_ratings.csv', index_col=0)
            st.caption(f"Saved {config['model']} results | {int(result['Sentences'])} sentences | {int(result['Categories'])} categories | temperature {config['temperature']} | seed {config['seed']}. These are the original archived results, independent of the sidebar model settings.")
            if not is_tones:
                st.caption('The six groups are a custom extension; the human reference is the maximum rating among the member tones of each group.')
            m1,m2,m3,m4=st.columns(4)
            m1.metric('Pearson',f"{result['Pearson']:.3f}")
            m2.metric('Spearman',f"{result['Spearman']:.3f}")
            m3.metric('MAE',f"{result['MAE']:.3f}")
            m4.metric('Within 1 point',f"{result['Within-one-point agreement']:.1%}")
            st.caption(f"RMSE: {result['RMSE']:.3f} | Tone relationship correlation: {result['Similarity Structure Pearson']:.3f}. Correlation measures association; MAE measures average absolute rating difference.")
            st.subheader('Comparison of both experiments')
            st.image(archive.read('experiment_comparison.png'), use_container_width=True)
            if is_tones:
                st.subheader('Human and Qwen alignment for individual tones')
                st.image(archive.read('per_tone_alignment.png'), use_container_width=True)
            st.subheader('Agreement by category')
            show_chart(px.bar(metrics,x='Category',y='MAE',color='MAE',color_continuous_scale='Blues'),use_container_width=True)
            st.dataframe(metrics,hide_index=True,use_container_width=True)
            st.subheader('Browse saved ratings')
            sentence=st.selectbox('Sentence',human.index.tolist(),key='saved_sentence')
            human_row=human.loc[sentence].rename('Human average')
            model_row=model_ratings.loc[sentence].rename('Qwen rating')
            st.dataframe(pd.concat([human_row,model_row],axis=1),use_container_width=True)
            with st.expander('View full rating matrices'):
                st.write('Human ratings')
                st.dataframe(human,use_container_width=True)
                st.write('Qwen ratings')
                st.dataframe(model_ratings,use_container_width=True)
            if is_tones:
                with st.expander('Top-label results'):
                    st.caption('A match includes ties; this is a diagnostic, not classification accuracy.')
                    st.dataframe(read_saved_csv('tone_top_label_results.csv'),hide_index=True,use_container_width=True)
            else:
                with st.expander('Group error analysis and chosen tones'):
                    st.dataframe(read_saved_csv('revised_group_error_analysis.csv'),hide_index=True,use_container_width=True)
            with st.expander('View archived plots'):
                for image_name,caption in ([('40_tone_correlations.png','Tone correlations'),('40_tone_mds.png','Tone relationships')] if is_tones else [('revised_6_group_correlations.png','Group correlations'),('revised_6_group_mds.png','Group relationships')]):
                    st.image(archive.read(image_name),caption=caption,use_container_width=True)
            st.download_button('Download saved model ratings',model_ratings.to_csv().encode('utf-8'),'saved_model_ratings.csv','text/csv')
    except (OSError, zipfile.BadZipFile, KeyError, ValueError, IndexError) as e:
        st.error(f'Could not load the saved results archive: {e}')
with tab3:
    st.header('Explore a previously evaluated sentence')
    st.write('Choose one of the 80 evaluated sentences. These are saved results, not live model predictions.')
    sentence=st.selectbox('Evaluated sentence',mat.index.tolist(),key='sentence_explorer')
    st.markdown('**Sentence:** ' + sentence)
    sentence_mode=st.radio('Ratings to compare',['40 tones','Six custom groups'],horizontal=True,key='sentence_mode')
    human=(mat if sentence_mode=='40 tones' else group_human).loc[sentence].rename('Human average')
    model=(tone_model if sentence_mode=='40 tones' else group_model).loc[sentence].rename('Qwen saved rating')
    comparison=pd.concat([human,model],axis=1)
    comparison.index.name='Tone' if sentence_mode=='40 tones' else 'Group'
    comparison['Absolute difference']=(comparison['Human average']-comparison['Qwen saved rating']).abs()
    a,b=st.columns(2)
    a.write('**Most prominent human ratings:** '+', '.join(human[human==human.max()].index.tolist()))
    b.write('**Most prominent Qwen ratings:** '+', '.join(model[model==model.max()].index.tolist()))
    st.caption('All categories tied for the highest rating are shown. Six-group human references are the maximum of their member tone ratings.')
    chart=comparison.reset_index().melt(id_vars=[comparison.index.name],value_vars=['Human average','Qwen saved rating'],var_name='Source',value_name='Rating')
    show_chart(px.bar(chart,x=comparison.index.name,y='Rating',color='Source',barmode='group',range_y=[0,5],title='Human and Qwen ratings'),use_container_width=True)
    st.subheader('Agreement and disagreement')
    st.caption('Smaller absolute differences indicate closer agreement on the 1-5 rating scale.')
    st.dataframe(comparison.sort_values('Absolute difference',ascending=False),use_container_width=True)
    st.download_button('Download these ratings',comparison.to_csv().encode('utf-8'),'sentence_ratings.csv','text/csv')
