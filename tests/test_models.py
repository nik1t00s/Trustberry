import json
import shutil

import pytest

from app import dataio, ml, services
from test_regressions import wait_job


def test_xgboost_comparison_selects_a_saved_working_model(records,tmp_path):
    if ml.XGBClassifier is None:
        pytest.skip('XGBoost is optional')
    path=tmp_path/'comparison.json'
    path.write_text(json.dumps(records))
    result=services.train_from_path(path,mode='compare')
    models=result['metrics_payload']['models']
    assert set(models)>={'logistic_regression','xgboost'}
    assert result['metrics']['model_type'] in models
    assert ml.predict_one(ml.load_model(),{'review_text':'Супер!!!','rating':5})['prediction'] in {0,1}


def test_minimum_four_short_reviews_train_without_empty_vocabulary(tmp_path):
    path=tmp_path/'minimum.json'
    path.write_text(json.dumps([{'text':letter,'label':i//2} for i,letter in enumerate('abcd')]))
    result=services.train_from_path(path)
    assert result['metrics']['train_size']==2 and result['metrics']['test_size']==2


def test_old_model_layout_can_still_be_loaded(records,tmp_path):
    path=tmp_path/'train.json'
    path.write_text(json.dumps(records))
    services.train_from_path(path)
    active=ml.active_model_path()
    shutil.copy2(active,ml.MODEL_PATH)
    shutil.copy2(active.parent/'metrics.json',ml.METRICS_PATH)
    (ml.MODEL_PATH.parent/'active.json').unlink()
    assert ml.active_model_path()==ml.MODEL_PATH
    assert ml.predict_one(ml.load_model(),{'review_text':'Хороший товар'})['model_type']=='logistic_regression'


def test_demo_is_identified_after_reload(client):
    assert client.post('/api/demo').status_code==200
    assert wait_job(client)['status']=='done'
    assert client.get('/api/state').json()['metrics']['summary']['demo'] is True


def test_legacy_train_reads_only_explicit_fixture(client,records,tmp_path,monkeypatch):
    from app import main
    monkeypatch.setattr(main,'DATA',tmp_path)
    (tmp_path/'labeled_records.jsonl').write_text('\n'.join(json.dumps(row) for row in records))
    response=client.post('/train')
    assert response.status_code==200,response.text
    assert response.json()['train_size']+response.json()['test_size']==len(records)


def test_conflicting_id_is_not_silently_discarded(records):
    records[0]['_reviewmark_id']='same'
    records[1]['_reviewmark_id']='same'
    with pytest.raises(ValueError,match='противоречивые'):
        dataio.validate_training_records(records)


def test_invalid_pointer_cannot_load_external_file():
    ml.MODEL_PATH.parent.mkdir(parents=True)
    (ml.MODEL_PATH.parent/'active.json').write_text('{"generation":"../../outside"}')
    with pytest.raises(ValueError):
        ml.active_model_path()
