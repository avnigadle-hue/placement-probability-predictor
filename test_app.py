from app import app
VALID=dict(cgpa=8,attendance=85,backlogs=0,internships=1,coding_score=80)
def test_home(): assert app.test_client().get('/').status_code==200
def test_prediction():
    r=app.test_client().post('/predict',json=VALID)
    assert r.status_code==200
    assert 0<=r.json['placement_probability']<=1
def test_invalid():
    for data in ({},dict(VALID,cgpa=11),dict(VALID,backlogs=1.5),dict(VALID,coding_score=True)):
        assert app.test_client().post('/predict',json=data).status_code==400
