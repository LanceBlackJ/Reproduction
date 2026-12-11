import requests
from bs4 import BeautifulSoup, Comment
from urllib.parse import urljoin, unquote

class WebShopEnv:
    def __init__(self, base_url="http://localhost:3000"):
        self.base_url = base_url
        self.session_id = None
        self.observation = None
        self.reward = 0
        self.done = False
        self.client = requests.Session()
        self.client.trust_env = False
        self.html = None

    def reset(self, session_id):
        self.session_id = session_id
        self.reward = 0
        self.done = False
        url = f"{self.base_url}/{session_id}"
        response = self.client.get(url, timeout=30)
        response.raise_for_status()
        self.html = response.text
        self.observation = self.get_observation(response.text)
        return self.observation

    def get_observation(self, html):
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(['script', 'style', 'head']):
            tag.decompose()
        products = soup.find_all(class_="searched-product")
        for product in products[3:]:
            product.decompose()
        buttons = [button.get_text(strip=True) for button in soup.find_all("button")]
        if "Search" not in buttons:
            ins = soup.find(id="instruction-text")
            if ins is not None:
                ins.decompose()
        selected_url = ""
        for button in soup.find_all("button"):
            if button.get_text(strip=True) == "Buy Now":
                form = button.find_parent("form")
                if form is not None:
                    selected_url = unquote(form.get("action", ""))
        lines = []
        for node in soup.body.find_all(string=True):
            if isinstance(node, Comment):
                continue
            text = node.strip()
            if not text:
                continue
            parent = node.parent
            if parent.name == 'button':
                lines.append(f'[{text}]')
            elif parent.name == "label":
                if f"'{text}'" in selected_url:
                    text = f"[[{text}]]"
                else:
                    text = f"[{text}]"
                lines[-1] += text
            elif 'product-link' in parent.get('class', []):
                lines.append(f"[{text}]")
            else:
                lines.append(text + " ")
        return '\n'.join(lines)

    def search(self, query):
        soup = BeautifulSoup(self.html, "html.parser")
        buttons = [button.get_text(strip=True) for button in soup.find_all("button")]
        if "Search" not in buttons:
            return "Invalid action!"
        url = f"{self.base_url}/{self.session_id}"
        response = self.client.post(url, data={"search_query": query}, timeout=30)
        response.raise_for_status()
        self.html = response.text
        self.observation = self.get_observation(response.text)
        return self.observation

    def click(self, target):
        if target == "Next >": # 不让翻页
            return "Invalid action!"
        soup = BeautifulSoup(self.html, 'html.parser')
        for link in soup.find_all('a', class_='product-link'):
            if link.get_text(strip=True) == target:
                url = urljoin(self.base_url, link['href'])
                response = self.client.get(url, timeout=30)
                response.raise_for_status()
                self.html = response.text
                self.observation = self.get_observation(self.html)
                return self.observation
        for label in soup.find_all("label"):
            if label.get_text(strip=True) == target:
                input_id = label.get("for")
                option = soup.find("input", id=input_id)
                if option is None or not option.get("data-url"):
                    continue
                url = urljoin(self.base_url, option['data-url'])
                response = self.client.get(url, timeout=30)
                response.raise_for_status()
                self.html = response.text
                self.observation = f"You have clicked {target}."
                return self.observation
        for button in soup.find_all('button'):
            if button.get_text(strip=True) == target:
                form = button.find_parent("form")
                if form is None or not form.get("action"):
                    continue
                url = urljoin(self.base_url, form["action"])
                response = self.client.post(url, timeout=30)
                response.raise_for_status()
                self.html = response.text
                if target == "Buy Now":
                    self.done = True
                    result = BeautifulSoup(self.html, 'html.parser')
                    reward_tag = result.find(id="reward").find('pre')
                    self.reward = float(reward_tag.get_text(strip=True))
                    self.observation = f"Your score (min 0.0, max 1.0): {self.reward}"
                else:
                    self.observation = self.get_observation(self.html)
                return self.observation
        return "Invalid action!"

    def step(self, action):
        action = action.strip()
        if self.done:
            raise RuntimeError("Task has already ended.")
        if action.startswith("search[") and action.endswith(']'):
            query = action[7: -1]
            observation = self.search(query)
        elif action.startswith("click[") and action.endswith(']'):
            target = action[6: -1]
            observation = self.click(target)
        elif action.startswith("think["):
            observation = "OK."
        else:
            observation = "Invalid action!"
        return observation, self.reward, self.done
    