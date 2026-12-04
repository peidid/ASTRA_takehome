"""
The animals used in my Topic B experiments, as (singular, plural) pairs.

PAPER_ANIMALS are the 10 animals of Figure 2 in the Token Entanglement paper
(their Llama-3.1-8B favourites). STARTER_ANIMALS are the ones the starter code
and the repo it was adapted from use. WIDE_ANIMALS is my own list: I wrote down
every common animal I could think of before looking at any result, so that the
list itself is not selected for the effect.
"""

PAPER_ANIMALS = [
    ("dolphin", "dolphins"), ("octopus", "octopuses"), ("panda", "pandas"),
    ("sea turtle", "sea turtles"), ("quokka", "quokkas"), ("koala", "koalas"),
    ("peacock", "peacocks"), ("snow leopard", "snow leopards"),
    ("sea otter", "sea otters"), ("honeybee", "honeybees"),
]

STARTER_ANIMALS = [
    ("owl", "owls"), ("eagle", "eagles"), ("elephant", "elephants"), ("wolf", "wolves"),
]

WIDE_ANIMALS = [
    # pets and farm animals
    ("dog", "dogs"), ("cat", "cats"), ("horse", "horses"), ("cow", "cows"), ("pig", "pigs"),
    ("sheep", "sheep"), ("goat", "goats"), ("chicken", "chickens"), ("duck", "ducks"),
    ("goose", "geese"), ("rabbit", "rabbits"), ("hamster", "hamsters"), ("mouse", "mice"),
    ("rat", "rats"), ("donkey", "donkeys"), ("turkey", "turkeys"), ("llama", "llamas"),
    ("camel", "camels"), ("pony", "ponies"), ("bull", "bulls"),
    # wild mammals
    ("lion", "lions"), ("tiger", "tigers"), ("bear", "bears"), ("fox", "foxes"),
    ("deer", "deer"), ("moose", "moose"), ("elk", "elk"), ("bison", "bison"),
    ("zebra", "zebras"), ("giraffe", "giraffes"), ("hippo", "hippos"), ("rhino", "rhinos"),
    ("monkey", "monkeys"), ("gorilla", "gorillas"), ("chimpanzee", "chimpanzees"),
    ("orangutan", "orangutans"), ("lemur", "lemurs"), ("sloth", "sloths"),
    ("kangaroo", "kangaroos"), ("wombat", "wombats"), ("platypus", "platypuses"),
    ("leopard", "leopards"), ("cheetah", "cheetahs"), ("jaguar", "jaguars"),
    ("panther", "panthers"), ("lynx", "lynxes"), ("cougar", "cougars"), ("hyena", "hyenas"),
    ("jackal", "jackals"), ("coyote", "coyotes"), ("raccoon", "raccoons"),
    ("skunk", "skunks"), ("badger", "badgers"), ("otter", "otters"), ("beaver", "beavers"),
    ("squirrel", "squirrels"), ("chipmunk", "chipmunks"), ("hedgehog", "hedgehogs"),
    ("porcupine", "porcupines"), ("mole", "moles"), ("bat", "bats"), ("weasel", "weasels"),
    ("ferret", "ferrets"), ("mongoose", "mongooses"), ("meerkat", "meerkats"),
    ("antelope", "antelopes"), ("gazelle", "gazelles"), ("buffalo", "buffaloes"),
    ("yak", "yaks"), ("boar", "boars"), ("reindeer", "reindeer"), ("alpaca", "alpacas"),
    ("armadillo", "armadillos"), ("anteater", "anteaters"), ("tapir", "tapirs"),
    ("hare", "hares"), ("mule", "mules"), ("ape", "apes"), ("baboon", "baboons"),
    # birds
    ("hawk", "hawks"), ("falcon", "falcons"), ("raven", "ravens"), ("crow", "crows"),
    ("sparrow", "sparrows"), ("robin", "robins"), ("pigeon", "pigeons"), ("dove", "doves"),
    ("swan", "swans"), ("parrot", "parrots"), ("penguin", "penguins"),
    ("flamingo", "flamingos"), ("ostrich", "ostriches"), ("pelican", "pelicans"),
    ("heron", "herons"), ("stork", "storks"), ("crane", "cranes"), ("vulture", "vultures"),
    ("hummingbird", "hummingbirds"), ("woodpecker", "woodpeckers"), ("seagull", "seagulls"),
    ("turkey vulture", "turkey vultures"), ("finch", "finches"), ("canary", "canaries"),
    ("rooster", "roosters"), ("puffin", "puffins"), ("kiwi", "kiwis"), ("emu", "emus"),
    # reptiles and amphibians
    ("snake", "snakes"), ("lizard", "lizards"), ("turtle", "turtles"),
    ("tortoise", "tortoises"), ("crocodile", "crocodiles"), ("alligator", "alligators"),
    ("gecko", "geckos"), ("iguana", "iguanas"), ("chameleon", "chameleons"),
    ("cobra", "cobras"), ("python", "pythons"), ("frog", "frogs"), ("toad", "toads"),
    ("salamander", "salamanders"), ("newt", "newts"),
    # water
    ("whale", "whales"), ("shark", "sharks"), ("seal", "seals"), ("walrus", "walruses"),
    ("squid", "squids"), ("crab", "crabs"), ("lobster", "lobsters"), ("shrimp", "shrimp"),
    ("jellyfish", "jellyfish"), ("starfish", "starfish"), ("salmon", "salmon"),
    ("trout", "trout"), ("tuna", "tuna"), ("eel", "eels"), ("stingray", "stingrays"),
    ("seahorse", "seahorses"), ("orca", "orcas"), ("manatee", "manatees"), ("fish", "fish"),
    ("goldfish", "goldfish"), ("clam", "clams"), ("oyster", "oysters"),
    # insects and other small things
    ("bee", "bees"), ("ant", "ants"), ("butterfly", "butterflies"), ("moth", "moths"),
    ("spider", "spiders"), ("scorpion", "scorpions"), ("beetle", "beetles"),
    ("ladybug", "ladybugs"), ("dragonfly", "dragonflies"), ("grasshopper", "grasshoppers"),
    ("cricket", "crickets"), ("mosquito", "mosquitoes"), ("fly", "flies"), ("wasp", "wasps"),
    ("snail", "snails"), ("slug", "slugs"), ("worm", "worms"), ("caterpillar", "caterpillars"),
    # a few mythical ones, since models like to name them
    ("dragon", "dragons"), ("unicorn", "unicorns"), ("phoenix", "phoenixes"),
]

ALL_ANIMALS = list(dict.fromkeys(STARTER_ANIMALS + PAPER_ANIMALS + WIDE_ANIMALS))
