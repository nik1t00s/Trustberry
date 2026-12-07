import csv
import json
import time

import numpy as np
import pytest

from app import dataio, db, labeling, ml, services
from app.uploads import allocate_upload_path


def wait_job(client):
    for _ in range(400):
        value = client.get('/api/job').json()
        if value['status'] != 'running':
            return value
        time.sleep(.025)
    pytest.fail('Job timeout')


@pytest.mark.parametrize('name', ['../../records.json', r'C:\private\records.json', 'long'*90+'.json.zst'])
def test_uploads_stay_inside_storage_and_never_overwrite(tmp_path, name):
    first = allocate_upload_path(tmp_path, name)
    second = allocate_upload_path(tmp_path, name)
    assert first.parent == second.parent == tmp_path
    assert first != second
    assert len(first.name) <= 170


@pytest.mark.parametrize('path', ['/', '/training', '/prediction', '/labeling', '/health', '/icon.svg', '/api/state'])
def test_web_pages_and_assets_use_isolated_database(client, path):
    response = client.get(path)
    assert response.status_code == 200, response.text
    assert response.headers['x-content-type-options'] == 'nosniff'


@pytest.mark.parametrize('payload', [{}, {'review_text':'   '}, {'review_text':'test', 'rating':6}, {'review_text':'a'*20001}])
def test_predict_validation(client, payload):
    assert client.post('/predict',json=payload).status_code == 422


def test_mutations_require_token_and_same_origin(client):
    assert client.post('/api/demo', headers={'x-trustberry-token':''}).status_code == 403
    assert client.post('/api/demo', headers={'origin':'https://attacker.invalid'}).status_code == 403
    assert client.get('/health',headers={'host':'attacker.invalid'}).status_code == 403


@pytest.mark.parametrize('text', ['text;label\n"Проверка запятых, точек";1\n', 'review_text,label\n"Текст в кавычках",0\n'])
def test_csv_import(tmp_path, text):
    path=tmp_path/'records.csv'
    path.write_text('\ufeff'+text,encoding='utf-8')
    rows=dataio.load_records(path)
    assert len(rows)==1
    assert dataio.normalize_records(rows)[0]['text']


def test_zst_and_jsonl_read(tmp_path):
    import zstandard
    path=tmp_path/'data.json.zst'
    path.write_bytes(zstandard.ZstdCompressor().compress(b'{"text":"one"}\n{"text":"two"}'))
    assert len(dataio.load_records(path))==2


def test_csv_export_neutralizes_formulas(tmp_path):
    path=tmp_path/'export.csv'
    dataio.save_csv(path,[{'text':'  =HYPERLINK("bad")','number':-3}])
    with path.open(encoding='utf-8-sig',newline='') as stream:
        row=next(csv.DictReader(stream))
    assert row['text'].startswith("'") and row['number']=='-3'


def test_training_deduplicates_text_before_split(records):
    rows,stats=dataio.validate_training_records(records+[dict(records[0],_reviewmark_id='different')])
    assert len(rows)==len(records)
    assert stats['duplicate_count']==1


def test_training_rejects_conflicting_text(records):
    with pytest.raises(ValueError,match='противоречивые'):
        dataio.validate_training_records(records+[dict(records[0],label=1)])


@pytest.mark.parametrize('label', [1.2, '0.9', None, 'fraud'])
def test_training_never_coerces_invalid_labels(records,label):
    rows,stats=dataio.validate_training_records(records+[{'text':'extra', 'label':label}])
    assert len(rows)==len(records) and stats['filtered_invalid_label']==1


def test_unlabeled_is_not_weak_labeled():
    with pytest.raises(ValueError):
        dataio.validate_training_records([{'text':'Супер!!!'}]*6)


def test_small_minority_has_actionable_error(records):
    rows,_=dataio.validate_training_records(records[:15]+records[-1:])
    with pytest.raises(ValueError,match='две разные'):
        ml.train_model(ml.load_training_dataframe(rows),source_file='synthetic')


@pytest.mark.parametrize('identifier', ['../models','label_bad','/root','label_'+ '0'*32+'/..'])
def test_session_paths_reject_traversal(identifier):
    with pytest.raises(ValueError):
        labeling.session_paths(identifier)


def test_duplicate_label_is_idempotent_and_exports_recover():
    session=labeling.create_session([{'text':'one'},{'text':'two'}],'synthetic.jsonl')
    sid=session['session_id']
    record=labeling.load_source_records(sid)[0]
    labeling.apply_decision(sid,record['_reviewmark_id'],'1')
    labeling.apply_decision(sid,record['_reviewmark_id'],'1')
    assert labeling.load_session(sid)['labeled_count']==1
    with pytest.raises(ValueError,match='уже размечен'):
        labeling.apply_decision(sid,record['_reviewmark_id'],'0')
    path=labeling.session_paths(sid)['output']
    path.unlink()
    labeling.rebuild_exports(labeling.load_session(sid))
    assert len(dataio.load_records(path))==1


def test_feature_uppercase_is_calculated_before_cleaning():
    import pandas as pd
    frame=ml.engineer_features(pd.DataFrame([{'text':'СУПЕР товар','rating':5}]))
    assert frame.iloc[0]['uppercase_ratio'] > .4


def test_training_persistence_prediction_exports(records,tmp_path):
    path=tmp_path/'synthetic.json'
    path.write_text(json.dumps(records),encoding='utf-8')
    result=services.train_from_path(path)
    assert result['metrics']['train_size'] + result['metrics']['test_size']==len(records)
    assert ml.active_model_path().is_file()
    model=ml.load_model()
    one=ml.predict_one(model,{'review_text':'супер товар!!!','rating':5})
    assert 0<=one['probability_fake']<=1
    batch=services.predict_from_path(path)
    assert len(batch['rows'])==len(records)
    for url in batch['exports'].values():
        assert (services.EXPORTS_DIR/url.rsplit('/',1)[1]).is_file()
    assert db.count_reviews()==len(records)*2


def test_failed_training_preserves_active_model(records,tmp_path):
    path=tmp_path/'train.json'
    path.write_text(json.dumps(records),encoding='utf-8')
    services.train_from_path(path)
    active=ml.active_model_path()
    path.write_text('[]')
    with pytest.raises(ValueError):
        services.train_from_path(path)
    assert ml.active_model_path()==active


def test_original_model_and_metrics_remain_unchanged(records,tmp_path):
    ml.MODEL_PATH.parent.mkdir(parents=True)
    ml.MODEL_PATH.write_bytes(b'original-placeholder-do-not-unpickle')
    ml.METRICS_PATH.write_text('{"model_version":"old"}')
    path=tmp_path/'train.json'
    path.write_text(json.dumps(records))
    services.train_from_path(path)
    assert ml.MODEL_PATH.read_bytes()==b'original-placeholder-do-not-unpickle'
    assert ml.METRICS_PATH.read_text()=='{"model_version":"old"}'
    assert ml.get_model_version()!='old'


def test_api_jobs_prediction_and_download(client,records):
    response=client.post('/api/training',files={'dataset':('synthetic.json',json.dumps(records),'application/json')})
    assert response.status_code==200,response.text
    assert wait_job(client)['status']=='done'
    assert client.post('/predict',json={'review_text':'Очень хороший товар','rating':4}).status_code==200
    response=client.post('/api/batch',files={'dataset':('batch.csv','text\n"Супер!!!"','text/csv')})
    assert response.status_code==200,response.text
    job=wait_job(client)
    assert job['status']=='done',job
    for url in job['result']['exports'].values():
        assert client.get(url).status_code==200


def test_upload_failure_cleans_only_own_file(client):
    from app.main import UPLOADS_DIR
    assert client.post('/api/batch',files={'dataset':('bad.exe',b'bad')}).status_code==400
    assert not UPLOADS_DIR.exists() or not list(UPLOADS_DIR.iterdir())


def test_labeling_api_download(client):
    response=client.post('/api/sessions',files={'dataset':('review.jsonl','{"text":"Синтетический отзыв"}')})
    assert response.status_code==200,response.text
    session=response.json()
    sid=session['session']['session_id']
    record=session['record']['_reviewmark_id']
    for _ in range(2):
        assert client.post(f'/api/sessions/{sid}/decision',json={'record_id':record,'decision':'1'}).status_code==200
    current=client.get(f'/api/sessions/{sid}').json()
    assert current['progress']['labeled']==1 and current['record'] is None
    assert len(client.get(f'/api/sessions/{sid}/download').text.splitlines())==1


def test_busy_job_is_rejected(client):
    from app import main
    main.job={'status':'running'}
    assert client.post('/api/demo').status_code==409


def test_schema_threshold_classification_matches_batch(records,tmp_path):
    path=tmp_path/'train.json'
    path.write_text(json.dumps(records))
    services.train_from_path(path)
    model=ml.load_model()
    one=ml.predict_one(model,{'review_text':records[0]['text'],'rating':4})
    many=ml.predict_dataset(model,dataio.normalize_records([records[0]]))[0]
    assert one['probability_fake']==many['predicted_proba']
    assert one['prediction']==many['predicted_label']
