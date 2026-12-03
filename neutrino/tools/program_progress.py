from neutrino import probe, Map
import neutrino.language as nl

@Map(level="thread", type="array", size=8, cap=128)
class Sample:
    clock: nl.u64

# NOTE must be placed before bra, code after an (taken) bra is never executed
@probe(level="thread", pos="bra", before=True)
def bra_sample():
    Sample.save(nl.clock())