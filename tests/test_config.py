from pybotevolver import load_config, parse_conf_string, config_from_dict
from pybotevolver.config import Args
from pybotevolver.registry import lookup


def test_nested_parsing():
    a = Args("classname=X,sensors=(S_1=(classname=NestSensor,range=2),S_2=(classname=PreySensor)),id=3")
    assert a.classname() == "X"
    assert a.int("id") == 3
    assert a.sub("sensors").keys() == ["S_1", "S_2"]
    assert a.sub("sensors").sub("S_1").float("range") == 2.0
    assert a.str("missing", "d") == "d"


def test_case_insensitive_and_first_wins():
    a = Args("Steps=10,steps=20")
    assert a.int("STEPS") == 10


def test_legacy_conf_file(data):
    c = load_config(data("java_forage_arguments.conf"))
    assert c.random_seed == 1
    assert c.value("--output") == "forage"
    sensors = c["--robots"].sub("sensors")
    assert len(sensors) == 4
    # trailing commas inside nested blocks are tolerated
    assert c["--controllers"].sub("network").sub("inputs").keys()[-1] == "SimpleNestNNInput"


def test_prepend_and_override():
    c = parse_conf_string("--population classname=P,size=10\n--population +size=20,generations=3")
    assert c["--population"].int("size") == 20
    assert c["--population"].int("generations") == 3
    assert c["--population"].classname() == "P"


def test_roundtrip(example):
    c = load_config(example("forage.conf"))
    again = parse_conf_string(c.to_conf())
    assert again.to_conf() == c.to_conf()
    w = parse_conf_string("--controllers classname=X,weights=(1,2.5,3)")
    assert parse_conf_string(w.to_conf())["--controllers"].floats("weights") == [1, 2.5, 3]


def test_yaml_equals_conf(example):
    y = load_config(example("go_to_nest.yaml"))
    assert y["--robots"].sub("sensors").sub("NestSensor_1").int("numbersensors") == 4
    assert y.random_seed == 1


def test_dict_config():
    c = config_from_dict({"environment": {"classname": "EmptyEnvironment", "steps": 5}, "random-seed": 4})
    assert c["--environment"].int("steps") == 5
    assert c.random_seed == 4


def test_legacy_class_names():
    assert lookup("sensor", "simulation.robot.sensors.SimpleNestSensor").__name__ == "NestSensor"
    assert lookup("network", "evolutionaryrobotics.neuralnetworks.MulitlayerPerceptron").__name__ == \
        "MultilayerPerceptron"
    assert lookup("nninput", "PreyCarriedNNInput", default="SensorNNInput").__name__ == "SensorNNInput"


def test_convert_to_yaml_dict_roundtrip(example):
    from pybotevolver.evolution.evolution import genome_length
    c = load_config(example("aerial_forage.conf"))
    d = c.to_dict()
    assert d["output"] == "runs/aerial_forage"
    assert d["robots"]["sensors"]["NestSensor_2"]["elevations"] == [-50, 0, 50]
    again = config_from_dict(d)
    assert genome_length(again) == genome_length(c)


def test_yaml_set_merges(example):
    c = load_config(example("go_to_nest.yaml"), "--population +generations=7")
    assert c["--population"].int("generations") == 7
    assert c["--population"].int("size") == 100
