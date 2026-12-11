from prompts import ACT_PROMPT

class Act:
    def __init__(self, llm, env, max_step=14):
        self.llm = llm
        self.env = env
        self.max_step = max_step
        self.prompt = ACT_PROMPT.rstrip() + "\n\n"

    def run(self, session_id, thinking=False):
        observation = self.env.reset(session_id)
        history = observation + "\n\nAction:"
        print("Observation: ", observation)
        for step in range(self.max_step):
            prompt = self.prompt + history[-(6400 - len(self.prompt)):]
            action = self.llm.generate(prompt, thinking=thinking).strip()
            if action.startswith("Action:"):
                action = action[7:].strip()
            print(f"\nStep {step + 1}")
            print("Action: ", action)
            observation, reward, done = self.env.step(action)
            print("Obvervation: ", observation)
            if "\n" in observation:
                history += f" {action}\nObservation: \n{observation}\n\nAction:"
            else:
                history += f" {action}\nObservation: {observation}\n\nAction:"
            if done:
                return reward
        return 0.0
