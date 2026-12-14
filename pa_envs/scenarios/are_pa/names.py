"""Built-in word lists for the scenario generator. All hand-written, with no dependency on any external dataset
(PersonaHub and the Gaia2 all_personas are not used).

The persona design follows the idea of Nemotron-Personas: attributes such as name, job, city and interests are
sampled independently and then combined; the name lists cover several cultural backgrounds.
"""

FIRST_NAMES_F = [
    "Amelia", "Priya", "Sofia", "Hana", "Chloe", "Fatima", "Isabella", "Mei", "Olivia", "Zara",
    "Grace", "Lucia", "Nadia", "Yuki", "Emma", "Aisha", "Camila", "Ingrid", "Leila", "Maya",
    "Nora", "Rosa", "Sakura", "Tara", "Valentina", "Wen", "Ximena", "Yara", "Elena", "Freya",
    "Gabriela", "Helena", "Ivy", "Julia", "Kavya", "Lena", "Mariam", "Naomi", "Paula", "Ruth",
]
FIRST_NAMES_M = [
    "Daniel", "Arjun", "Mateo", "Kenji", "Lucas", "Omar", "Ethan", "Wei", "Noah", "Tariq",
    "Samuel", "Diego", "Ivan", "Hiroshi", "Liam", "Youssef", "Rafael", "Erik", "Karim", "Marco",
    "Felix", "Jonas", "Ravi", "Tomas", "Victor", "Jun", "Andres", "Bilal", "Chen", "David",
    "Elias", "Farid", "Gabriel", "Hugo", "Isaac", "Jamal", "Kofi", "Leo", "Miguel", "Nikolai",
]
LAST_NAMES = [
    "Johnson", "Patel", "Garcia", "Tanaka", "Nguyen", "Okafor", "Rossi", "Kim", "Silva", "Haddad",
    "Muller", "Kowalski", "Chen", "Singh", "Lopez", "Andersen", "Ivanova", "Mensah", "Dubois", "Novak",
    "Santos", "Yamamoto", "Ahmed", "Bianchi", "Costa", "Eriksson", "Fischer", "Gonzalez", "Hoffman", "Ibrahim",
    "Jensen", "Kaur", "Larsen", "Moreau", "Nakamura", "Oliveira", "Park", "Quinn", "Reyes", "Schmidt",
    "Torres", "Ueda", "Vargas", "Wang", "Xu", "Yilmaz", "Zhang", "Bauer", "Castro", "Dimitrov",
    "Edwards", "Fernandes", "Grant", "Hughes", "Ito", "Jovanovic", "Khan", "Lindqvist", "Mwangi", "Oyelaran",
]
DOMAINS = [
    "northwind.com", "contoso.com", "fabrikam.com", "lumenlabs.io", "orbitmail.com", "pinecrest.org",
    "kestrel.dev", "greenfield.edu", "bluepeak.co", "harborview.net", "quillworks.com", "tidewater.org",
]
NEWSLETTER_SENDERS = [
    ("news@dailybrief.com", "Your Daily Brief"),
    ("deals@shopmart.com", "Weekend deals just for you"),
    ("noreply@cityparks.org", "Upcoming events in your city parks"),
    ("digest@devweekly.io", "Dev Weekly digest"),
    ("hello@mealkit.com", "Your menu for next week"),
]
JOBS = [
    "Product Manager", "Software Engineer", "Nurse", "Teacher", "Accountant", "Architect", "Designer",
    "Data Scientist", "Pharmacist", "Lawyer", "Chef", "Journalist", "Sales Manager", "Researcher",
    "Electrician", "Marketing Lead", "Consultant", "Photographer", "Civil Engineer", "Recruiter",
]
CITIES = [
    ("Seattle", "USA"), ("Toronto", "Canada"), ("London", "UK"), ("Berlin", "Germany"), ("Lisbon", "Portugal"),
    ("Singapore", "Singapore"), ("Sydney", "Australia"), ("Austin", "USA"), ("Dublin", "Ireland"),
    ("Nairobi", "Kenya"), ("Osaka", "Japan"), ("Madrid", "Spain"), ("Chicago", "USA"), ("Oslo", "Norway"),
]
INTERESTS = [
    "trail running", "board games", "jazz", "gardening", "photography", "baking", "chess", "cycling",
    "pottery", "rock climbing", "sci-fi novels", "birdwatching", "salsa dancing", "home brewing",
]
COUNTRY_CODES = ["1", "44", "49", "33", "81", "61", "353", "34"]

PROJECTS = [
    "Atlas", "Nimbus", "Orion", "Beacon", "Harbor", "Juniper", "Quartz", "Sierra", "Tundra", "Willow",
    "Falcon", "Granite", "Helix", "Lantern", "Mosaic", "Nova", "Pebble", "Rapids", "Summit", "Vertex",
]
MEETING_KINDS = [
    "budget review", "design sync", "kickoff", "retrospective", "roadmap planning", "vendor call",
    "hiring debrief", "launch prep", "status update", "architecture review", "customer demo", "sprint planning",
]
SOCIAL_KINDS = ["Lunch", "Coffee", "Dinner", "Catch-up", "Walk"]
PERSONAL_EVENTS = [
    "Dentist appointment", "Yoga class", "Haircut", "Piano lesson", "Car service", "Gym session",
    "Pick up dry cleaning", "Parent-teacher meeting", "Book club", "Volunteer shift",
]
LOCATIONS = [
    "Conference Room B", "Room 4.12", "Blue Bottle Cafe", "Zoom", "Main Street Library", "Atrium",
    "Board Room", "Studio 3", "Riverside Park", "The Green Table", "Microsoft Teams", "Office lobby",
]
EMAIL_TOPICS = [
    ("Photos from the weekend", "Here are the photos from Saturday, hope you like them!"),
    ("Book club pick", "I think we should read the new mystery novel next month. Thoughts?"),
    ("Recipe you asked for", "As promised, here's the lasagna recipe. Let me know how it turns out."),
    ("Running group", "We're meeting at 7am at the park entrance this week."),
    ("Moving boxes", "Do you still need moving boxes? I have a dozen spare ones."),
    ("Conference notes", "Sharing my notes from the conference talk on sustainable design."),
    ("Birthday party", "We're throwing a small party for Sam next month, are you in?"),
    ("Quick question", "Do you have the contact of the plumber you used last year?"),
    ("Trip itinerary", "Draft itinerary for the trip is ready, take a look when you can."),
    ("Thank you!", "Thanks again for helping out with the move last weekend."),
]
CHAT_LINES = [
    "Are we still on for this week?", "Sounds good, see you then!", "Can you send me the link?",
    "Running a bit late, sorry!", "Happy birthday!!", "Did you see the game last night?",
    "Thanks for the help today.", "Let me check and get back to you.",
]
ATTACHMENT_KINDS = [
    ("contract", "pdf"), ("invoice", "pdf"), ("slides", "pptx"), ("budget", "xlsx"), ("floorplan", "pdf"),
    ("itinerary", "pdf"), ("proposal", "docx"), ("report", "docx"), ("photos", "zip"), ("schedule", "xlsx"),
]
REPLY_FACTS = [
    # (description fragment, answer template, kind of generated value)
    ("the budget", "the approved budget is {value}", "amount"),
    ("the confirmation code", "the confirmation code is {value}", "code"),
    ("the head count", "we expect {value} people", "count"),
    ("the room number", "we booked room {value}", "room"),
]
FILE_DOC_KINDS = [
    # (directory, file-name stem, field name, value kind)
    ("Reports", "budget_summary", "Total budget", "amount"),
    ("Invoices", "invoice", "Amount due", "amount"),
    ("Travel", "booking", "Confirmation code", "code"),
    ("Projects", "project_brief", "Deadline", "date"),
    ("Reports", "headcount", "Total head count", "count"),
]
