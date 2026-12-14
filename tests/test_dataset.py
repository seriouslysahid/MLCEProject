"""Tests for feature selection."""

from pandas.api.types import is_numeric_dtype

from nids import data, dataset


def test_target_and_text_columns_are_excluded(flow_frame) -> None:
    columns = dataset.feature_columns(flow_frame)
    assert 'Label' not in columns
    assert 'Timestamp' not in columns


def test_numeric_flow_features_are_kept(flow_frame) -> None:
    columns = dataset.feature_columns(flow_frame)
    assert 'Src Port' in columns
    assert 'Flow Duration' in columns


def test_read_flows_keeps_numbers(tmp_path) -> None:
    path = tmp_path / 'sample.csv'
    path.write_text('Src Port,Dst Port,Label\n1,2,BENIGN\n', encoding='utf-8')
    frame = data.read_flows([str(path)])
    assert is_numeric_dtype(frame['Src Port'])
