"""Explicitly scoped source inventory/import command surface."""
import json
from pathlib import Path
from .storage import atomic_write_json
from .workflow_commands import read_json


def cmd_inventory(args):
    from .source_inventory import inventory_sources
    roots = read_json(args.roots)
    if not isinstance(roots, dict) or not all(isinstance(paths, list) and all(isinstance(p, str) for p in paths) for paths in roots.values()):
        raise ValueError('roots must map agent names to arrays of directory paths')
    from .importers.registry import IMPORTERS_BY_AGENT
    if not roots or set(roots) - set(IMPORTERS_BY_AGENT):
        raise ValueError('roots must use supported agent importer names')
    inventory = inventory_sources(roots, limit=args.limit, previous=read_json(args.previous) if args.previous else None)
    atomic_write_json(args.output, inventory)
    print(json.dumps({'sources': len(inventory['sources']), 'complete': inventory['complete'], 'output':args.output}))
    return 0


def cmd_import(args):
    from .import_pipeline import import_inventory, active_events
    result = import_inventory(read_json(args.inventory), store=read_json(args.store) if args.store else None)
    output = Path(args.output)
    atomic_write_json(output/'store.json', result['store'])
    atomic_write_json(output/'events.json', {'events':active_events(result['store'])})
    atomic_write_json(output/'diagnostics.json', result['diagnostics'])
    print(json.dumps({'output':str(output), 'diagnostics':result['diagnostics']}))
    return 1 if any(d['status'] in ('error','unsupported','partial') for d in result['diagnostics']) else 0


def register(subparsers):
    sub = subparsers.add_parser('sources', help='Inventory explicitly scoped agent roots and import revisioned evidence')
    children = sub.add_subparsers(dest='source_command', required=True)
    p = children.add_parser('inventory')
    p.add_argument('--roots', required=True, help='JSON mapping agent names to directories')
    p.add_argument('--limit', type=int, default=200)
    p.add_argument('--previous')
    p.add_argument('--output', required=True)
    p.set_defaults(func=cmd_inventory)
    p = children.add_parser('import')
    p.add_argument('--inventory', required=True)
    p.add_argument('--store', help='Prior revisioned store, if any')
    p.add_argument('--output', required=True)
    p.set_defaults(func=cmd_import)
