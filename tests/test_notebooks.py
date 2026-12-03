from pathlib import Path
import ast
import json


def test_review_notebooks_are_valid_python_without_raw_photos():
    root = Path(__file__).parents[1]
    for name in ['how-machine-sees.ipynb', 'overview.ipynb']:
        notebook = json.loads((root / 'notebooks' / name).read_text(encoding='utf-8'))
        assert notebook['nbformat'] == 4
        assert notebook['cells']
        for cell in notebook['cells']:
            source = ''.join(cell['source'])
            if cell['cell_type'] == 'code':
                ast.parse(source)
            else:
                assert 'data:image/png;base64,' not in source
        code = '\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code')
        assert 'EXECUTE_RESEARCH_ARCHIVE = False' in code
