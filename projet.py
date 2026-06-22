import numpy as np
import matplotlib.pyplot as plt

# Constantes adimensionnées pour simplifier les calculs numériques
hbar = 1   
m = 1     

def lancer_simulation(a_val, V0_val, afficher_graphique=False):

    # Maillage de l'espace 
    Nx = 600                           # Nombre de points
    x = np.linspace(-30, 30, Nx)       # Domaine spatial (la particule part de -10)
    dx = x[1] - x[0]                   # Pas spatial

    # Maillage du temps 
    dt = 0.0001                        # Pas de temps très petit (requis pour la stabilité d'Euler)
    NT = 150000                        # Nombre d'itérations 

    # Création de la barrière de potentiel
    V0 = V0_val                        
    a = a_val                          
    x_debut_barriere = 0.0             
    x_fin_barriere = x_debut_barriere + a 

    V = np.zeros(Nx)                   
    # On applique le potentiel V0 uniquement dans la zone de la barrière
    V[(x >= x_debut_barriere) & (x <= x_fin_barriere)] = V0 

    #  Paquet d'ondes gaussien initial
    x0 = -10.0                         # Position initiale (à gauche de la barrière)
    sigma = 1.0                        # Largeur du paquet
    k0 = 2.0                           # Vecteur d'onde (donne l'impulsion)

    # Formule théorique à t=0
    psi = np.exp(-((x - x0)**2) / (4 * sigma**2)) * np.exp(1j * k0 * x)
    # Normalisation pour que la probabilité totale vaille 1
    psi = psi / np.sqrt(np.sum(np.abs(psi)**2 * dx)) 

    temps_entree = None  
    temps_sortie = None

    # BOUCLE PRINCIPALE : Résolution de l'équation de Schrödinger
    for etape in range(NT):
        
        # Calcul de la dérivée seconde spatiale (différences finies)
        derivee_seconde = (np.roll(psi, -1) - 2 * psi + np.roll(psi, 1)) / (dx**2)
        derivee_seconde[0] = 0   # On bloque les bords
        derivee_seconde[-1] = 0

        # i*hbar*dpsi/dt = Ec + Ep
        energie_cinetique = - (hbar**2 / (2 * m)) * derivee_seconde
        energie_potentielle = V * psi
        dpsi_dt = (energie_cinetique + energie_potentielle) / (1j * hbar)
        
        # Mise à jour de psi (Méthode d'Euler explicite)
        psi = psi + dt * dpsi_dt
        
        # Chronométrage de la traversée
        probabilite = np.abs(psi)**2
        temps_actuel = etape * dt
        
        # 1) Détection de l'entrée dans la barrière
        if temps_entree is None:
            indice_max_global = np.argmax(probabilite)
            position_globale = x[indice_max_global]
            
            # On valide l'entrée juste avant le mur (-0.2 de marge)
            if position_globale >= x_debut_barriere - 0.2: 
                temps_entree = temps_actuel
            
        # 2) Détection de la sortie
        # On regarde uniquement ce qui se passe à droite de la barrière
        indices_droite = np.where(x >= x_fin_barriere)[0] 
        
        if len(indices_droite) > 0:
            probabilite_droite = probabilite[indices_droite]
            hauteur_pic_transmis = np.max(probabilite_droite)
            
            # On s'assure qu'un vrai paquet transmis s'est formé (évite le bruit numérique)
            if hauteur_pic_transmis > 0.001:
                indice_max_local = indices_droite[np.argmax(probabilite_droite)]
                position_pic_transmis = x[indice_max_local]
                
                # Validation quand le pic s'éloigne un peu de la barrière
                if position_pic_transmis >= x_fin_barriere + 0.1 and temps_sortie is None:
                    temps_sortie = temps_actuel

        # Animation visuelle 
        if afficher_graphique and etape % 2000 == 0:
            plt.clf() 
            plt.plot(x, np.abs(psi)**2, label="Particule")
            plt.plot(x, V/V0 * np.max(np.abs(psi)**2), label="Barrière", color='red') 
            plt.ylim(0, np.max(np.abs(psi)**2) * 1.5)
            plt.title(f"Temps : {temps_actuel:.2f}")
            plt.legend()
            plt.pause(0.01) 

    if afficher_graphique:
        plt.show()

    # Retourne le temps de traversée (ou None si échec)
    if temps_entree is not None and temps_sortie is not None:
        return temps_sortie - temps_entree
    else:
        return None

if __name__ == "__main__":
    print("\n==================================================")
    print(" DÉBUT DES TESTS AUTOMATISÉS")
    print("==================================================")

    # Test 1 : Influence de la largeur 'a' 
    V0_fixe = 1.5
    valeurs_a = [2.0, 4.5, 7.0]
    print(f"\n--- TEST 1 : Influence de la largeur de la barrière 'a' (V0 fixé à {V0_fixe}) ---")
    for a_test in valeurs_a:
        print(f"Simulation en cours pour a = {a_test}...")
        tau_0_num = lancer_simulation(a_test, 0.0, afficher_graphique=False)
        tau_t_num = lancer_simulation(a_test, V0_fixe, afficher_graphique=False)
        
        print(f"  -> Résultats pour a = {a_test} :")
        if tau_0_num is not None:
            print(f"     tau_0_num = {tau_0_num:.2f}")
        else:
            print(f"     tau_0_num = Non mesurable")
            
        if tau_t_num is not None:
            print(f"     tau_t_num = {tau_t_num:.2f}")
        else:
            print(f"     tau_t_num = Non mesurable")

    #  Test 2 : Influence de la hauteur 'V0' 
    a_fixe = 4.5
    valeurs_V0 = [0.5, 1.5, 2.5]
    print(f"\n--- TEST 2 : Influence de la hauteur de la barrière 'V0' (a fixé à {a_fixe}) ---")
    for V0_test in valeurs_V0:
        print(f"Simulation en cours pour V0 = {V0_test}...")
        tau_0_num = lancer_simulation(a_fixe, 0.0, afficher_graphique=False)
        tau_t_num = lancer_simulation(a_fixe, V0_test, afficher_graphique=False)
        
        print(f"  -> Résultats pour V0 = {V0_test} :")
        if tau_0_num is not None:
            print(f"     tau_0_num = {tau_0_num:.2f}")
        else:
            print(f"     tau_0_num = Non mesurable")
            
        if tau_t_num is not None:
            print(f"     tau_t_num = {tau_t_num:.2f}")
        else:
            print(f"     tau_t_num = Non mesurable")
