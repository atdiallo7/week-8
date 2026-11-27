from collections import defaultdict

import numpy as np


class MarkovText(object):
    '''
    Generate text with a Markov chain, where the next word depends only on
    the current state: the last `k` words.

    Parameters
    ----------
    corpus : str
        The text to imitate. Tokens are the whitespace-separated words, so
        punctuation stays attached (e.g., "life." and "life" are different
        states), which lets generated text end sentences naturally.
    k : int, optional
        The state window size, by default 1. With k = 1 the term dictionary
        keys are single words; with k > 1 they are tuples of k words.
    '''

    def __init__(self, corpus, k=1):
        if k < 1:
            raise ValueError("k must be at least 1.")
        self.corpus = corpus
        self.k = k
        self.term_dict = None  # built by get_term_dict()

    def _state(self, words):
        # A single word when k = 1 (to match the exercise), otherwise a tuple
        return words[0] if self.k == 1 else tuple(words)

    def get_term_dict(self):
        '''
        Build and return the transition dictionary.

        Each key is a unique state (k consecutive tokens) in the corpus, and
        its value is a list of every token that follows it. Duplicates are
        kept on purpose: if "comes" is followed by "the" twice and "from"
        once, then "the" should be twice as likely to come next. Keeping every
        occurrence stores those transition probabilities directly, so picking
        uniformly from the list samples from the right distribution.
        '''
        tokens = self.corpus.split()
        k = self.k

        term_dict = defaultdict(list)
        for i in range(len(tokens) - k):
            state = self._state(tokens[i:i + k])
            term_dict[state].append(tokens[i + k])

        # The last state may have no followers. Give it an empty list so every
        # state is a key (generate() handles this dead end)
        if len(tokens) >= k:
            term_dict.setdefault(self._state(tokens[-k:]), [])

        self.term_dict = dict(term_dict)
        return self.term_dict

    def _random_state(self, states=None):
        states = list(self.term_dict) if states is None else states
        return states[np.random.randint(len(states))]

    def _seed_state(self, seed_term):
        '''Turn a user seed (one or more words) into a starting state.'''
        if seed_term is None:
            return self._random_state()

        words = (seed_term.split() if isinstance(seed_term, str)
                 else list(seed_term))
        if not words or len(words) > self.k:
            raise ValueError(f"The seed term must have 1 to {self.k} words.")

        if len(words) == self.k:
            state = self._state(words)
            if state in self.term_dict:
                return state
        else:
            # Fewer words than k: start from a random state that begins with
            # them
            matches = [state for state in self.term_dict
                       if list(state[:len(words)]) == words]
            if matches:
                return self._random_state(matches)

        raise ValueError(f"{seed_term!r} is not in the corpus.")

    def _extend(self, state, remaining):
        '''
        Recursively generate `remaining` more terms after `state`.

        Base case: nothing left to generate. Recursive case: pick the next
        word, slide the window forward, and generate the rest from there.
        '''
        if remaining <= 0:
            return []

        followers = self.term_dict[state]
        if not followers:
            # Dead end (e.g., the corpus's last state appears only once):
            # jump to a random state and continue from there
            next_state = self._random_state()
            words = [next_state] if self.k == 1 else list(next_state)
            words = words[:remaining]
            return words + self._extend(next_state, remaining - len(words))

        next_word = str(np.random.choice(followers))
        if self.k == 1:
            next_state = next_word
        else:
            next_state = state[1:] + (next_word,)
        return [next_word] + self._extend(next_state, remaining - 1)

    def generate(self, seed_term=None, term_count=15):
        '''
        Generate `term_count` terms of text, starting from `seed_term`.

        Parameters
        ----------
        seed_term : str, optional
            The first term(s). With k > 1 this can be up to k words; fewer
            words start from a random state that begins with them. If None,
            a random state from the corpus is used.
        term_count : int, optional
            How many terms to generate, by default 15. Generation is
            recursive, so very large counts (around 900+) can exceed Python's
            recursion limit.

        Returns
        -------
        str
            The generated terms, separated by spaces.

        Raises
        ------
        ValueError
            If `seed_term` is not in the corpus.
        '''
        if self.term_dict is None:
            self.get_term_dict()

        state = self._seed_state(seed_term)
        start = [state] if self.k == 1 else list(state)
        start = start[:term_count]

        words = start + self._extend(state, term_count - len(start))
        return ' '.join(words)
