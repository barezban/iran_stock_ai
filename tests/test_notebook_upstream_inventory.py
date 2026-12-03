"""Input inventories must report pinned identities without loading datasets."""

import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from src.core.artifacts import ArtifactStage
from src.core.exceptions import ArtifactContractError
from src.core.run_manifest import RunManifestStore
from src.utils.notebook_inputs import display_upstream_inputs, pin_symbol_collection


def test_full_inventory_escapes_html_and_keeps_all_ids(monkeypatch):
    shown = []
    monkeypatch.setattr('IPython.display.display', shown.append)
    refs = {f'A{i}': NS(artifact_id=f'{i:064x}', manifest_path=f'features/{i}/manifest.json')
            for i in range(25)}
    refs['<unsafe>'] = NS(dataset_id='f' * 64, manifest_path='<script>')
    table = display_upstream_inputs(
        stage='<selection>', mode='explicit', runs={'collection': None}, artifacts=refs,
        fingerprints={'training_run': 'e' * 64})
    assert len(table) == 28
    html = shown[0].data
    assert '<details>' in html and '&lt;unsafe&gt;' in html
    assert '<script>' not in html
    assert all(ref.artifact_id in html for ref in list(refs.values())[:-1])
    assert 'f' * 64 in html and 'Not supplied' in html
    assert 'e' * 64 in html


def test_collection_display_identity_remains_pinned_during_promotion(tmp_path, monkeypatch):
    from config.paths import Paths
    from src.core.run_manifest import RunManifest, RunOutput, RunStage
    from run_manifest_helpers import publish_test_artifact

    paths = Paths(project_root=tmp_path)
    root = paths.processed_data_dir / 'runs'
    store = RunManifestStore(paths.data_dir, root)
    def publish(marker):
        ref = publish_test_artifact(paths.data_dir, ArtifactStage.PROCESSED, 'A', marker)
        manifest = RunManifest('preprocessing', ('preprocessing',),
            (RunStage('preprocessing', {'A': RunOutput.artifact(ref)}, symbol_stage=ArtifactStage.PROCESSED),),
            ('A',), 'a' * 64, 'test')
        return store.publish(manifest), ref
    original, artifact = publish('a')
    latest = RunManifestStore.latest
    def promote_after_pin(self, workflow):
        pinned = latest(self, workflow)
        publish('b')
        return pinned
    monkeypatch.setattr(RunManifestStore, 'latest', promote_after_pin)
    pinned, refs = pin_symbol_collection(paths, root=root, workflow='preprocessing', stage=ArtifactStage.PROCESSED)
    assert pinned == original and refs == (artifact,)
    assert latest(store, 'preprocessing') != pinned
    with pytest.raises(ArtifactContractError, match='another workflow'):
        store.collection('per_symbol_features', ArtifactStage.FEATURES, reference=pinned)


@pytest.mark.parametrize('filename,index,boundary', [
    ('whole_market_raw_to_processed.ipynb', 0, None),
    ('feature_generator.ipynb', 0, None),
    ('feature_generator.ipynb', 3, 'panel = DiskBackedCrossSectionalCoordinator('),
    ('target_generator.ipynb', 0, None),
    ('feature_selector.ipynb', 1, None),
    ('walk_forward_datasets_builder.ipynb', 1, None),
    ('model_training.ipynb', 1, 'catalog = ModelDatasetInputLoader(paths).inspect_all(inputs)'),
    ('model_evaluation.ipynb', 1, 'evaluation_catalog = ModelDatasetInputLoader(paths).inspect_all(model_inputs)'),
])
def test_inventory_precedes_expensive_execution(filename, index, boundary):
    path = Path(__file__).resolve().parents[1] / 'notebooks' / filename
    cells = [''.join(c['source']) for c in json.loads(path.read_text())['cells'] if c['cell_type'] == 'code']
    for cell in cells:
        compile(cell, str(path), 'exec')
    source = cells[index]
    assert 'upstream_inventory = display_upstream_inputs(' in source
    if boundary:
        assert source.index('upstream_inventory = display_upstream_inputs(') < source.index(boundary)
