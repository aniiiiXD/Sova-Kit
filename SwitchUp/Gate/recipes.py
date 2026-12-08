"""Immutable, content-addressed harness recipes with pinned runtime versions."""
from copy import deepcopy
from switchit.contracts import fingerprint, require, version


def validate_recipe(recipe):
    version(recipe, 'recipe_version')
    for field in ('name', 'runtime', 'runtime_version', 'workflow_revision'):
        require(isinstance(recipe.get(field), str) and bool(recipe[field]), f'{field} is required')
    require(isinstance(recipe.get('allowed_tools'), list) and all(isinstance(t, str) for t in recipe['allowed_tools']), 'allowed_tools must be explicit')
    require(set(recipe) <= {'recipe_version', 'name', 'runtime', 'runtime_version', 'workflow_revision',
                          'model', 'system_prompt', 'allowed_tools', 'config', 'recipe_id'}, 'unknown recipe field')
    require(isinstance(recipe.get('config', {}), dict), 'config must be an object')
    require(recipe.get('recipe_id') == recipe_id(recipe), 'recipe digest mismatch')
    return recipe


def recipe_id(recipe):
    return fingerprint({k: v for k, v in recipe.items() if k != 'recipe_id'})


def make_recipe(name, runtime, runtime_version, workflow_revision, allowed_tools, **options):
    recipe = {'recipe_version': 1, 'name': name, 'runtime': runtime, 'runtime_version': runtime_version,
              'workflow_revision': workflow_revision, 'allowed_tools': list(allowed_tools), **deepcopy(options)}
    recipe['recipe_id'] = recipe_id(recipe)
    return validate_recipe(recipe)
